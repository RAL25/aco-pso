"""Ponto de entrada de linha de comando (CLI) da aplicação ACO-PSO."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from aco_pso.algorithms.aco import ACOConfig
from aco_pso.algorithms.pso import PSOConfig
from aco_pso.experiments import (
    ExperimentConfig,
    ExperimentRunner,
    ResultStorage,
    TSPConfig,
    VALID_EXPERIMENT_ALGORITHMS,
    executar_experimento_aco_puro,
    executar_testes_aco,
    executar_testes_pso_classico,
    rodar_experimento_completo,
)
from aco_pso.utils.config import (
    DIRETORIO_GRAFICOS,
    DIRETORIO_RESULTADOS,
    NUM_EXECUCOES,
    NUM_PARTICULAS,
    PSO_ITERACOES,
)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aco-pso",
        description="Execução de experimentos ACO, PSO e híbridos ACO-PSO para o TSP.",
    )
    parser.add_argument(
        "modo",
        nargs="?",
        default="run",
        choices=[
            "run",
            "list",
            "hybrid",
            "hybrid-classico",
            "aco",
            "aco-puro",
        ],
        help=(
            "'run' (executor padronizado com CSV/JSON/estatísticas, padrão), "
            "'list' (listar experimentos salvos), ou modos legados: "
            "'hybrid', 'hybrid-classico', 'aco', 'aco-puro'."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Caminho para arquivo JSON de configuração de experimento (modo 'run').",
    )
    parser.add_argument(
        "--algoritmo",
        type=str,
        default="comparative",
        choices=list(VALID_EXPERIMENT_ALGORITHMS),
        help="Estratégia do modo 'run' (padrão: comparative).",
    )
    parser.add_argument(
        "--cidades",
        type=int,
        default=20,
        help="Quantidade de cidades para o modo 'run' (padrão: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2020,
        help="Semente aleatória da instância TSP (padrão: 2020).",
    )
    parser.add_argument(
        "--tamanhos",
        type=int,
        nargs="+",
        default=None,
        help="Lista de quantidades de cidades para modos legados (ex.: --tamanhos 10 20).",
    )
    parser.add_argument(
        "--execucoes",
        type=int,
        default=5,
        help="Número de execuções independentes (padrão: 5 no modo 'run').",
    )
    parser.add_argument(
        "--particulas",
        type=int,
        default=10,
        help="Número de partículas do PSO (padrão: 10).",
    )
    parser.add_argument(
        "--pso-iteracoes",
        type=int,
        default=10,
        help="Número máximo de iterações do PSO (padrão: 10).",
    )
    parser.add_argument(
        "--aco-iteracoes",
        type=int,
        default=200,
        help="Número máximo de iterações do ACO (padrão: 200).",
    )
    parser.add_argument(
        "--inercia",
        type=str,
        default="linear_decay",
        choices=["clerc", "linear_decay", "exponential_decay", "constant"],
        help="Estratégia de inércia do PSO (padrão: linear_decay).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DIRETORIO_RESULTADOS),
        help=f"Diretório de saída dos resultados (padrão: {DIRETORIO_RESULTADOS}).",
    )
    parser.add_argument(
        "--sem-graficos",
        action="store_true",
        help="Desativa a geração de gráficos PNG.",
    )
    parser.add_argument(
        "--nao-salvar",
        action="store_true",
        help="Executa o modo 'run' sem gravar arquivos em disco.",
    )
    return parser


def _print_experiment_summary(data: dict) -> None:
    print("\n" + "=" * 78)
    print(f"EXPERIMENTO CONCLUÍDO: {data['experiment_id']}")
    print("=" * 78)
    for algo, res in data.get("algorithms", {}).items():
        s = res["statistics"]
        c = res["computational_summary"]
        print(
            f"  [{algo:<18}] Média: {s['mean']:8.2f} (±{s['std']:6.2f}) | "
            f"Melhor: {s['min']:8.2f} | Tempo médio: {c['total_time_mean_s']:.3f}s | "
            f"Avaliações: {c['total_evaluations_mean']:.0f}"
        )

    for label, test in data.get("statistical_tests", {}).items():
        print(f"\n  Teste {label}: {test['interpretation']}")

    saved = data.get("saved_paths", {})
    if saved:
        print(f"\nResultados salvos em: {saved.get('root')}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    gerar_graficos = not args.sem_graficos

    if args.modo == "list":
        storage = ResultStorage(args.output_dir)
        records = storage.list_experiments()
        if not records:
            print(f"Nenhum experimento encontrado em '{args.output_dir}'.")
            return 0
        for rec in records:
            print(
                f"{rec['experiment_id']} | modo={rec['algorithm']} | "
                f"cidades={rec['num_cities']} | execuções={rec['num_runs']} | "
                f"data={rec.get('created_at_utc', '-')}"
            )
        return 0

    if args.modo == "run":
        if args.config:
            cfg = ExperimentConfig.load(args.config)
            if args.sem_graficos:
                cfg.generate_plots = False
            if args.nao_salvar:
                cfg.save_results = False
        else:
            cfg = ExperimentConfig(
                experiment_name=f"{args.algoritmo}_{args.cidades}c",
                algorithm=args.algoritmo,
                num_runs=args.execucoes,
                tsp=TSPConfig(num_cities=args.cidades, seed=args.seed),
                aco=ACOConfig(
                    alpha=1.0,
                    beta=2.0,
                    rho=0.3,
                    q=10.0,
                    num_ants=20,
                    max_iterations=args.aco_iteracoes,
                    stagnation_limit=40,
                ),
                pso=PSOConfig(
                    num_particles=args.particulas,
                    max_iterations=args.pso_iteracoes,
                    stagnation_limit=5,
                    inertia_strategy=args.inercia,
                    seed=42,
                ),
                generate_plots=gerar_graficos,
                save_results=not args.nao_salvar,
                output_root=args.output_dir,
            )
        data = ExperimentRunner(cfg).run()
        _print_experiment_summary(data)
        return 0

    # Modos legados (compatibilidade Etapa 1)
    plots_dir = args.output_dir if args.output_dir != str(DIRETORIO_RESULTADOS) else str(DIRETORIO_GRAFICOS)
    if args.modo == "aco-puro":
        executar_experimento_aco_puro(
            tamanhos_cidades=args.tamanhos,
            num_execucoes=args.execucoes,
        )
    elif args.modo == "aco":
        executar_testes_aco(
            tamanhos_problema=args.tamanhos,
            num_execucoes=args.execucoes,
            gerar_graficos=gerar_graficos,
            output_dir=plots_dir,
        )
    elif args.modo == "hybrid-classico":
        executar_testes_pso_classico(
            tamanhos_problema=args.tamanhos,
            num_execucoes=args.execucoes,
            num_particulas=args.particulas,
            pso_iteracoes=args.pso_iteracoes,
            gerar_graficos=gerar_graficos,
            output_dir=plots_dir,
        )
    else:
        rodar_experimento_completo(
            tamanhos_problema=args.tamanhos,
            num_execucoes=args.execucoes,
            num_particulas=args.particulas,
            pso_iteracoes=args.pso_iteracoes,
            gerar_graficos=gerar_graficos,
            output_dir=plots_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
