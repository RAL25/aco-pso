"""Orquestração dos experimentos padronizados (Etapas 5-7) e wrappers da Etapa 1."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import statistics
import time
from typing import Any

from aco_pso.algorithms.aco import (
    ACOConfig,
    AntColonyOptimization,
    executar_aco,
    executar_aco_classico,
    executar_aco_puro,
)
from aco_pso.algorithms.hybrid import (
    CooperativeHybridACOPSO,
    CooperativeHybridConfig,
    DynamicHybridACOPSO,
    DynamicHybridConfig,
    HybridACOPSO,
    HybridConfig,
    extrair_parametros_otimizados,
    otimizar_parametros_aco_com_pso,
    otimizar_parametros_aco_com_pso_classico,
)
from aco_pso.evaluation import (
    ComputationalMetrics,
    MemoryTracker,
    calcular_estatisticas,
    compare_computational_cost,
    descriptive_statistics,
    friedman_test,
    imprimir_resumo,
    summarize_computational_cost,
    wilcoxon_signed_rank,
)
from aco_pso.experiments.config import ExperimentConfig
from aco_pso.experiments.storage import (
    ResultStorage,
    collect_environment_metadata,
    generate_experiment_id,
)
from aco_pso.problems import TSPInstance, gerar_cidades, gerar_matriz_distancias
from aco_pso.utils.config import (
    ALFA,
    BETA,
    DIRETORIO_GRAFICOS,
    NUM_EXECUCOES,
    NUM_FORMIGAS_PADRAO,
    NUM_PARTICULAS,
    PSO_CLASSICO_ITERACOES,
    PSO_ITERACOES,
    Q,
    RHO_FINAL,
    SEEDS_GRAFOS,
    TAMANHOS_PROBLEMA,
    TAMANHOS_PROBLEMA_CLASSICO,
)


class ExperimentRunner:
    """Executor padronizado de experimentos reprodutíveis com métricas e armazenamento."""

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config = config or ExperimentConfig()
        self.config.validate()

    def _resolve_strategies(self) -> list[str]:
        mode = self.config.algorithm
        if mode == "comparative":
            return ["aco", "aco_pso"]
        if mode == "all_strategies":
            return ["aco", "aco_pso", "dynamic_hybrid", "cooperative_hybrid"]
        return [mode]

    def _run_single_aco(
        self,
        instance: TSPInstance,
        run_index: int,
        seed: int,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], ComputationalMetrics]:
        solver = AntColonyOptimization(self.config.aco)
        with MemoryTracker(enabled=self.config.track_memory) as mem:
            res = solver.solve(
                instance,
                seed=seed,
                on_progress=on_progress,
                should_stop=should_stop,
            )

        comp = ComputationalMetrics(
            algorithm="aco",
            total_time_s=res.elapsed_time,
            tuning_time_s=0.0,
            final_aco_time_s=res.elapsed_time,
            total_evaluations=res.evaluations,
            tuning_evaluations=0,
            final_aco_evaluations=res.evaluations,
            iterations=res.iterations,
            pso_iterations=0,
            peak_memory_kb=mem.peak_kb,
        )
        run_record = {
            "run_index": run_index,
            "seed": seed,
            "best_distance": res.best_distance,
            "best_route": res.best_route,
            "history_best": res.history_best,
            "history_mean": res.history_mean,
            "pso_history_best": [],
            "pso_history_diversity": [],
            "stopped_by": res.stopped_by,
            "parameters": res.parameters,
            "computational": comp.to_dict(),
        }
        return run_record, comp

    def _run_single_hybrid(
        self,
        strategy: str,
        instance: TSPInstance,
        run_index: int,
        seed: int,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], ComputationalMetrics]:
        pso_seed = self.config.base_seed + 5000 + run_index * 37
        train_base = self.config.base_seed + 10000 + run_index * 100
        train_seeds = [train_base + i for i in range(self.config.hybrid_eval_runs)]

        with MemoryTracker(enabled=self.config.track_memory) as mem:
            if strategy == "aco_pso":
                hcfg = HybridConfig(
                    pso_config=self.config.pso,
                    aco_eval_max_iterations=self.config.hybrid_eval_max_iterations,
                    aco_eval_stagnation_limit=self.config.hybrid_eval_stagnation_limit,
                    aco_eval_runs=self.config.hybrid_eval_runs,
                    aco_final_max_iterations=self.config.aco.max_iterations,
                    aco_final_stagnation_limit=self.config.aco.stagnation_limit,
                    initial_pheromone=self.config.aco.initial_pheromone,
                    training_seed_base=train_base,
                    validation_seed_base=seed,
                    pso_seed=pso_seed,
                )
                res = HybridACOPSO(hcfg).solve(
                    instance,
                    pso_seed=pso_seed,
                    validation_seed=seed,
                    training_seeds=train_seeds,
                    on_progress=on_progress,
                    should_stop=should_stop,
                )
            elif strategy == "dynamic_hybrid":
                dcfg = DynamicHybridConfig(
                    num_ants=self.config.aco.num_ants,
                    initial_pheromone=self.config.aco.initial_pheromone,
                    max_iterations=self.config.aco.max_iterations,
                    stagnation_limit=self.config.aco.stagnation_limit,
                    adaptation_interval=self.config.dynamic_adaptation_interval,
                    swarm_size=self.config.dynamic_swarm_size,
                    seed=seed,
                )
                res = DynamicHybridACOPSO(dcfg).solve(
                    instance,
                    seed=seed,
                    on_progress=on_progress,
                    should_stop=should_stop,
                )
            elif strategy == "cooperative_hybrid":
                ccfg = CooperativeHybridConfig(
                    pso_config=self.config.pso,
                    aco_eval_max_iterations=self.config.hybrid_eval_max_iterations,
                    aco_eval_stagnation_limit=self.config.hybrid_eval_stagnation_limit,
                    aco_eval_runs=self.config.hybrid_eval_runs,
                    aco_final_max_iterations=self.config.aco.max_iterations,
                    aco_final_stagnation_limit=self.config.aco.stagnation_limit,
                    initial_pheromone=self.config.aco.initial_pheromone,
                    training_seed_base=train_base,
                    validation_seed_base=seed,
                    pso_seed=pso_seed,
                    elite_archive_size=self.config.cooperative_elite_size,
                    warm_start_strength=self.config.cooperative_warm_start_strength,
                    elitist_weight=self.config.cooperative_elitist_weight,
                )
                res = CooperativeHybridACOPSO(ccfg).solve(
                    instance,
                    pso_seed=pso_seed,
                    validation_seed=seed,
                    training_seeds=train_seeds,
                    on_progress=on_progress,
                    should_stop=should_stop,
                )
            else:
                raise ValueError(f"Estratégia desconhecida: {strategy}")

        comp = ComputationalMetrics(
            algorithm=strategy,
            total_time_s=res.total_elapsed_time,
            tuning_time_s=res.pso_result.elapsed_time,
            final_aco_time_s=res.final_aco_result.elapsed_time,
            total_evaluations=res.total_evaluations,
            tuning_evaluations=res.tuning_evaluations,
            final_aco_evaluations=res.final_aco_result.evaluations,
            iterations=res.final_aco_result.iterations,
            pso_iterations=res.pso_result.iterations,
            peak_memory_kb=mem.peak_kb,
        )
        run_record = {
            "run_index": run_index,
            "seed": seed,
            "pso_seed": pso_seed,
            "best_distance": res.best_distance,
            "best_route": res.best_route,
            "history_best": res.final_aco_result.history_best,
            "history_mean": res.final_aco_result.history_mean,
            "pso_history_best": res.pso_result.history_best,
            "pso_history_diversity": res.pso_result.history_diversity,
            "pso_cache_hits": res.pso_result.cache_hits,
            "stopped_by": res.final_aco_result.stopped_by,
            "parameters": res.best_aco_config.to_dict(),
            "computational": comp.to_dict(),
        }
        return run_record, comp

    def run(
        self,
        *,
        instance: TSPInstance | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Executa o experimento completo, calcula análises e opcionalmente salva resultados."""
        exp_id = generate_experiment_id(self.config.experiment_name)
        tsp_instance = instance or TSPInstance.generate(
            num_cities=self.config.tsp.num_cities,
            seed=self.config.tsp.seed,
            perimeter=self.config.tsp.perimeter,
            name=self.config.tsp.name,
        )

        strategies = self._resolve_strategies()
        algorithms_results: dict[str, Any] = {}
        start_total = time.perf_counter()

        for strategy in strategies:
            runs_data: list[dict[str, Any]] = []
            comp_list: list[ComputationalMetrics] = []

            for run_idx in range(self.config.num_runs):
                if should_stop is not None and should_stop():
                    break

                # Sementes de validação idênticas entre estratégias para comparação pareada justa
                run_seed = self.config.base_seed + run_idx

                def _emit(payload: dict[str, Any], _algo: str = strategy, _idx: int = run_idx) -> None:
                    if on_progress is not None:
                        on_progress(
                            {
                                **payload,
                                "algorithm": _algo,
                                "run_index": _idx + 1,
                                "total_runs": self.config.num_runs,
                            }
                        )

                if strategy == "aco":
                    rec, comp = self._run_single_aco(
                        tsp_instance,
                        run_idx + 1,
                        run_seed,
                        on_progress=_emit,
                        should_stop=should_stop,
                    )
                else:
                    rec, comp = self._run_single_hybrid(
                        strategy,
                        tsp_instance,
                        run_idx + 1,
                        run_seed,
                        on_progress=_emit,
                        should_stop=should_stop,
                    )

                runs_data.append(rec)
                comp_list.append(comp)

            if not runs_data:
                continue

            distances = [r["best_distance"] for r in runs_data]
            best_idx = distances.index(min(distances))
            algorithms_results[strategy] = {
                "runs": runs_data,
                "distances": distances,
                "best_distance": runs_data[best_idx]["best_distance"],
                "best_route": runs_data[best_idx]["best_route"],
                "best_parameters": runs_data[best_idx]["parameters"],
                "statistics": descriptive_statistics(distances),
                "computational_summary": summarize_computational_cost(comp_list),
            }

        # Testes estatísticos e comparações de custo computacional
        statistical_tests: dict[str, Any] = {}
        cost_comparisons: dict[str, Any] = {}
        algo_names = list(algorithms_results.keys())

        if "aco" in algorithms_results:
            aco_dists = algorithms_results["aco"]["distances"]
            aco_comp = algorithms_results["aco"]["computational_summary"]
            for other in algo_names:
                if other == "aco":
                    continue
                other_dists = algorithms_results[other]["distances"]
                if len(aco_dists) == len(other_dists) and len(aco_dists) >= 1:
                    statistical_tests[f"wilcoxon_aco_vs_{other}"] = wilcoxon_signed_rank(
                        aco_dists,
                        other_dists,
                        name_a="aco",
                        name_b=other,
                    )
                cost_comparisons[f"aco_vs_{other}"] = compare_computational_cost(
                    aco_comp,
                    algorithms_results[other]["computational_summary"],
                )

        if len(algo_names) >= 3:
            min_len = min(len(algorithms_results[a]["distances"]) for a in algo_names)
            if min_len >= 2:
                groups = {a: algorithms_results[a]["distances"][:min_len] for a in algo_names}
                statistical_tests["friedman_all"] = friedman_test(groups)

        experiment_data: dict[str, Any] = {
            "experiment_id": exp_id,
            "experiment_name": self.config.experiment_name,
            "algorithm_mode": self.config.algorithm,
            "total_wall_time_s": time.perf_counter() - start_total,
            "config": self.config.to_dict(),
            "environment": collect_environment_metadata(),
            "tsp_instance": tsp_instance.to_dict(),
            "algorithms": algorithms_results,
            "statistical_tests": statistical_tests,
            "cost_comparisons": cost_comparisons,
            "saved_paths": {},
        }

        if self.config.save_results:
            storage = ResultStorage(self.config.output_root)
            dirs = storage.prepare_experiment_dirs(exp_id)
            if self.config.generate_plots and algorithms_results:
                from aco_pso.visualization.plots import generate_experiment_plots

                plot_paths = generate_experiment_plots(
                    experiment_data,
                    tsp_instance,
                    output_dir=dirs["plots"],
                )
                experiment_data["plot_files"] = {k: str(v) for k, v in plot_paths.items()}

            saved = storage.save_experiment(experiment_data, self.config, dirs=dirs)
            experiment_data["saved_paths"] = {k: str(v) for k, v in saved.items()}

        return experiment_data


# ============================================================
# Funções legadas preservadas para compatibilidade (Etapa 1)
# ============================================================
def _obter_seed_grafo(n: int, seeds_grafos: dict[int, int]) -> int:
    return seeds_grafos.get(n, n * 100 + n)


def rodar_experimento_completo(
    *,
    tamanhos_problema: list[int] | None = None,
    seeds_grafos: dict[int, int] | None = None,
    num_execucoes: int = NUM_EXECUCOES,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_ITERACOES,
    gerar_graficos: bool = True,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> dict[int, dict]:
    """Executa o experimento comparativo ACO Clássico vs ACO + PSO 5D (program-modificado2.py)."""
    tamanhos = list(tamanhos_problema) if tamanhos_problema is not None else list(TAMANHOS_PROBLEMA)
    seeds = dict(seeds_grafos) if seeds_grafos is not None else dict(SEEDS_GRAFOS)

    historico_medias_classicas: list[float] = []
    historico_medias_otimizadas: list[float] = []
    resultados: dict[int, dict] = {}

    if gerar_graficos:
        from aco_pso.visualization import (
            plotar_comparacao_boxplot,
            plotar_convergencia_aco_comparativo,
            plotar_convergencia_pso,
            plotar_grafico_barras_geral,
        )

    for n in tamanhos:
        cidades = gerar_cidades(n, seed=_obter_seed_grafo(n, seeds))
        distancias = gerar_matriz_distancias(cidades, arredondar=False)

        print("\n" + "=" * 70)
        print(f"PROCESSO DE OTIMIZAÇÃO E COMPARATIVO PARA {n} CIDADES")
        print("=" * 70)

        tempo_pso_ini = time.time()
        config_otima = otimizar_parametros_aco_com_pso(
            distancias,
            n,
            num_particulas=num_particulas,
            pso_iteracoes=pso_iteracoes,
        )
        tempo_pso_fim = time.time()

        params = extrair_parametros_otimizados(config_otima)
        a_ot = params["alpha"]
        b_ot = params["beta"]
        r_ot = params["rho"]
        q_ot = params["q"]
        na_ot = params["na"]

        print("\n" + "-" * 50)
        print(f"CONFIGURAÇÃO ENCONTRADA PELO PSO PARA {n} CIDADES:")
        print(
            f"  > Alpha (α): {a_ot:.4f} | Beta (β): {b_ot} | "
            f"Rho (ρ): {r_ot:.4f} | Q: {q_ot:.4f} | Formigas (na): {na_ot}"
        )
        print(f"Tempo de Execução do PSO: {tempo_pso_fim - tempo_pso_ini:.2f}s")
        print("-" * 50)

        distancias_classicas = []
        distancias_otimizadas = []
        hist_conv_classico_ex = None
        hist_conv_otimizado_ex = None

        print(f"Executando Prova Estatística ({num_execucoes} execuções) para {n} cidades...")
        for i in range(num_execucoes):
            res_cl = executar_aco(
                distancias,
                seed=100 + i,
                alpha=ALFA,
                beta=BETA,
                rho=RHO_FINAL,
                q=Q,
                num_formigas=NUM_FORMIGAS_PADRAO,
            )
            distancias_classicas.append(res_cl["melhor_distancia"])

            res_ot = executar_aco(
                distancias,
                seed=100 + i,
                alpha=a_ot,
                beta=b_ot,
                rho=r_ot,
                q=q_ot,
                num_formigas=na_ot,
            )
            distancias_otimizadas.append(res_ot["melhor_distancia"])

            if i == 0:
                hist_conv_classico_ex = res_cl["historico"]
                hist_conv_otimizado_ex = res_ot["historico"]

        media_cl = statistics.mean(distancias_classicas)
        media_ot = statistics.mean(distancias_otimizadas)
        historico_medias_classicas.append(media_cl)
        historico_medias_otimizadas.append(media_ot)

        print(f"\nResultados Parciais ({n} Cidades):")
        print(f"  > ACO CLÁSSICO:  Média = {media_cl:.2f} | Melhor = {min(distancias_classicas):.2f}")
        print(f"  > ACO + PSO:     Média = {media_ot:.2f} | Melhor = {min(distancias_otimizadas):.2f}")

        if gerar_graficos and hist_conv_classico_ex is not None and hist_conv_otimizado_ex is not None:
            plotar_comparacao_boxplot(distancias_classicas, distancias_otimizadas, n, output_dir=output_dir)
            plotar_convergencia_aco_comparativo(
                hist_conv_classico_ex,
                hist_conv_otimizado_ex,
                n,
                output_dir=output_dir,
            )
            plotar_convergencia_pso(config_otima["historico"], n, output_dir=output_dir)

        resultados[n] = {
            "cidades": cidades,
            "distancias": distancias,
            "config_otima": config_otima,
            "parametros_otimizados": params,
            "tempo_pso": tempo_pso_fim - tempo_pso_ini,
            "distancias_classicas": distancias_classicas,
            "distancias_otimizadas": distancias_otimizadas,
            "estat_classico": calcular_estatisticas(distancias_classicas),
            "estat_otimizado": calcular_estatisticas(distancias_otimizadas),
        }

    if gerar_graficos and tamanhos:
        plotar_grafico_barras_geral(
            tamanhos,
            historico_medias_classicas,
            historico_medias_otimizadas,
            output_dir=output_dir,
        )

    return resultados


def executar_testes_aco(
    *,
    tamanhos_problema: list[int] | None = None,
    seeds_grafos: dict[int, int] | None = None,
    num_execucoes: int = NUM_EXECUCOES,
    gerar_graficos: bool = True,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> dict[int, dict]:
    tamanhos = (
        list(tamanhos_problema)
        if tamanhos_problema is not None
        else list(TAMANHOS_PROBLEMA_CLASSICO)
    )
    seeds = dict(seeds_grafos) if seeds_grafos is not None else dict(SEEDS_GRAFOS)
    resultados: dict[int, dict] = {}

    for n in tamanhos:
        cidades = gerar_cidades(n, seed=_obter_seed_grafo(n, seeds))
        distancias = gerar_matriz_distancias(cidades, arredondar=True)

        solucoes, tempos, iteracoes, rotas = [], [], [], []
        historicos_media, historicos_melhor = [], []

        print(f"\nExecutando problema com {n} cidades...")
        for execucao in range(num_execucoes):
            seed_execucao = 10000 + n * 100 + execucao
            resultado = executar_aco_classico(distancias, seed_execucao, ALFA, BETA, RHO_FINAL, Q)

            solucoes.append(resultado["melhor_distancia"])
            tempos.append(resultado["tempo"])
            iteracoes.append(resultado["iteracoes"])
            rotas.append(resultado["melhor_rota"])
            historicos_media.append(resultado["historico_media"])
            historicos_melhor.append(resultado["historico_melhor"])

            print(
                f"Execução {execucao + 1:02d} | "
                f"Melhor distância = {resultado['melhor_distancia']:.2f} | "
                f"Tempo = {resultado['tempo']:.4f}s | "
                f"Iterações = {resultado['iteracoes']}"
            )

        indice_melhor = solucoes.index(min(solucoes))
        resultados[n] = {
            "cidades": cidades,
            "distancias": distancias,
            "solucoes": solucoes,
            "tempos": tempos,
            "iteracoes": iteracoes,
            "rotas": rotas,
            "melhor_rota": rotas[indice_melhor],
            "historicos_media": historicos_media,
            "historicos_melhor": historicos_melhor,
            "estat_solucoes": calcular_estatisticas(solucoes),
            "estat_tempos": calcular_estatisticas(tempos),
            "estat_iteracoes": calcular_estatisticas(iteracoes),
        }

    imprimir_resumo(resultados)

    if gerar_graficos:
        from aco_pso.visualization import (
            plotar_barras_media_desvio,
            plotar_boxplot_solucoes,
            plotar_boxplot_tempos,
            plotar_melhor_por_iteracao,
        )

        plotar_boxplot_solucoes(resultados, output_dir=output_dir)
        plotar_boxplot_tempos(resultados, output_dir=output_dir)
        plotar_barras_media_desvio(resultados, output_dir=output_dir)
        plotar_melhor_por_iteracao(resultados, output_dir=output_dir)

    return resultados


def executar_testes_pso_classico(
    *,
    tamanhos_problema: list[int] | None = None,
    seeds_grafos: dict[int, int] | None = None,
    num_execucoes: int = NUM_EXECUCOES,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_CLASSICO_ITERACOES,
    gerar_graficos: bool = False,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> tuple[dict[int, dict], dict[int, dict]]:
    tamanhos = list(tamanhos_problema) if tamanhos_problema is not None else [100]
    seeds = dict(seeds_grafos) if seeds_grafos is not None else dict(SEEDS_GRAFOS)

    print("\n" + "#" * 60)
    print("FASE 1: TESTANDO O ACO CLÁSSICO (PARÂMETROS FIXOS)")
    print("#" * 60)
    resultados_aco = executar_testes_aco(
        tamanhos_problema=tamanhos,
        seeds_grafos=seeds,
        num_execucoes=num_execucoes,
        gerar_graficos=False,
        output_dir=output_dir,
    )

    print("\n\n" + "#" * 60)
    print("FASE 2: TESTANDO O ACO OTIMIZADO PELO PSO")
    print("#" * 60)
    resultados_pso: dict[int, dict] = {}

    for n in tamanhos:
        cidades = gerar_cidades(n, seed=_obter_seed_grafo(n, seeds))
        distancias = gerar_matriz_distancias(cidades, arredondar=True)

        print("\n" + "=" * 60)
        print(f"OTIMIZANDO PARÂMETROS COM PSO PARA {n} CIDADES")
        print("=" * 60)

        tempo_inicio_pso = time.time()
        melhor_global = otimizar_parametros_aco_com_pso_classico(
            distancias,
            num_particulas=num_particulas,
            pso_iteracoes=pso_iteracoes,
        )
        duracao_pso = time.time() - tempo_inicio_pso
        print(
            f"\n[!] O PSO demorou {duracao_pso:.2f} segundos "
            f"({duracao_pso / 60:.2f} minutos) para encontrar a melhor configuração."
        )

        alpha_pso = melhor_global["alpha"]
        beta_pso = melhor_global["beta"]
        rho_pso = melhor_global["rho"]
        q_pso = melhor_global["q"]

        solucoes, tempos, iteracoes, rotas = [], [], [], []
        for execucao in range(num_execucoes):
            seed_execucao = 10000 + n * 100 + execucao
            resultado = executar_aco_classico(
                distancias,
                seed_execucao,
                alpha_pso,
                beta_pso,
                rho_pso,
                q_pso,
            )
            solucoes.append(resultado["melhor_distancia"])
            tempos.append(resultado["tempo"])
            iteracoes.append(resultado["iteracoes"])
            rotas.append(resultado["melhor_rota"])

        indice_melhor = solucoes.index(min(solucoes))
        resultados_pso[n] = {
            "solucoes": solucoes,
            "tempos": tempos,
            "iteracoes": iteracoes,
            "estat_solucoes": calcular_estatisticas(solucoes),
            "estat_tempos": calcular_estatisticas(tempos),
            "estat_iteracoes": calcular_estatisticas(iteracoes),
            "melhor_rota": rotas[indice_melhor],
        }

    print("\nRESUMO DO ACO + PSO:")
    imprimir_resumo(resultados_pso)

    if gerar_graficos:
        from aco_pso.visualization import plotar_comparacao_barras

        plotar_comparacao_barras(resultados_aco, resultados_pso, output_dir=output_dir)

    return resultados_aco, resultados_pso


def executar_experimento_aco_puro(
    *,
    tamanhos_cidades: list[int] | None = None,
    num_execucoes: int = NUM_EXECUCOES,
) -> dict[int, list[dict]]:
    return executar_aco_puro(
        tamanhos_cidades=tamanhos_cidades,
        num_execucoes=num_execucoes,
    )
