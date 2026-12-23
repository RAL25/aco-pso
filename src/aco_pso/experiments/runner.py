"""Orquestração dos experimentos ACO, PSO e híbrido ACO-PSO."""

from pathlib import Path
import statistics
import time

from aco_pso.algorithms.aco import executar_aco, executar_aco_classico, executar_aco_puro
from aco_pso.algorithms.hybrid import (
    extrair_parametros_otimizados,
    otimizar_parametros_aco_com_pso,
    otimizar_parametros_aco_com_pso_classico,
)
from aco_pso.evaluation import calcular_estatisticas, imprimir_resumo
from aco_pso.problems import gerar_cidades, gerar_matriz_distancias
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
    """Executa os testes exclusivos do ACO clássico com estagnação (program-modificado.py)."""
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

        solucoes = []
        tempos = []
        iteracoes = []
        rotas = []
        historicos_media = []
        historicos_melhor = []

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
    """Executa Fase 1 (ACO clássico) e Fase 2 (ACO + PSO 4D) — program-modificado1.py."""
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

        print(f"\nParâmetros encontrados para {n} cidades:")
        print(
            f"Alpha: {alpha_pso:.2f} | Beta: {beta_pso:.2f} | "
            f"Rho: {rho_pso:.2f} | Q: {q_pso:.2f}"
        )
        print(f"\nExecutando {num_execucoes} testes do ACO com esses parâmetros...")

        solucoes = []
        tempos = []
        iteracoes = []
        rotas = []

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

            print(
                f"Execução {execucao + 1:02d} | "
                f"Melhor distância = {resultado['melhor_distancia']:.2f} | "
                f"Tempo = {resultado['tempo']:.4f}s | "
                f"Iterações = {resultado['iteracoes']}"
            )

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
    """Executa o experimento do ACO puro (legacy/aco-puro.py)."""
    return executar_aco_puro(
        tamanhos_cidades=tamanhos_cidades,
        num_execucoes=num_execucoes,
    )
