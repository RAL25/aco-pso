"""Ponto de entrada de linha de comando (CLI) da aplicação ACO-PSO."""

import argparse
from collections.abc import Sequence

from aco_pso.experiments import (
    executar_experimento_aco_puro,
    executar_testes_aco,
    executar_testes_pso_classico,
    rodar_experimento_completo,
)
from aco_pso.utils.config import (
    DIRETORIO_GRAFICOS,
    NUM_EXECUCOES,
    NUM_PARTICULAS,
    PSO_ITERACOES,
)


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aco-pso",
        description="Execução de experimentos ACO, PSO e híbrido ACO-PSO para o TSP.",
    )
    parser.add_argument(
        "modo",
        nargs="?",
        default="hybrid",
        choices=["hybrid", "hybrid-classico", "aco", "aco-puro"],
        help=(
            "Modo de execução: 'hybrid' (ACO vs ACO+PSO 5D, padrão), "
            "'hybrid-classico' (ACO vs ACO+PSO 4D), "
            "'aco' (ACO com estagnação) ou 'aco-puro' (ACO iterações fixas)."
        ),
    )
    parser.add_argument(
        "--tamanhos",
        type=int,
        nargs="+",
        default=None,
        help="Lista de quantidades de cidades a testar (ex.: --tamanhos 10 20).",
    )
    parser.add_argument(
        "--execucoes",
        type=int,
        default=NUM_EXECUCOES,
        help=f"Número de execuções independentes (padrão: {NUM_EXECUCOES}).",
    )
    parser.add_argument(
        "--particulas",
        type=int,
        default=NUM_PARTICULAS,
        help=f"Número de partículas do PSO (padrão: {NUM_PARTICULAS}).",
    )
    parser.add_argument(
        "--pso-iteracoes",
        type=int,
        default=PSO_ITERACOES,
        help=f"Número de iterações do PSO (padrão: {PSO_ITERACOES}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DIRETORIO_GRAFICOS),
        help=f"Diretório para salvar gráficos gerados (padrão: {DIRETORIO_GRAFICOS}).",
    )
    parser.add_argument(
        "--sem-graficos",
        action="store_true",
        help="Desativa a geração de gráficos PNG.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = construir_parser()
    args = parser.parse_args(argv)
    gerar_graficos = not args.sem_graficos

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
            output_dir=args.output_dir,
        )
    elif args.modo == "hybrid-classico":
        executar_testes_pso_classico(
            tamanhos_problema=args.tamanhos,
            num_execucoes=args.execucoes,
            num_particulas=args.particulas,
            pso_iteracoes=args.pso_iteracoes,
            gerar_graficos=gerar_graficos,
            output_dir=args.output_dir,
        )
    else:
        rodar_experimento_completo(
            tamanhos_problema=args.tamanhos,
            num_execucoes=args.execucoes,
            num_particulas=args.particulas,
            pso_iteracoes=args.pso_iteracoes,
            gerar_graficos=gerar_graficos,
            output_dir=args.output_dir,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
