"""Implementação do ACO Puro com número fixo de iterações (origem: legacy/aco-puro.py)."""

import random

from aco_pso.problems.tsp import (
    calcular_distancia_rota,
    gerar_cidades,
    gerar_matriz_distancias,
)
from aco_pso.utils.config import (
    ACO_PURO_ALPHA,
    ACO_PURO_BETA,
    ACO_PURO_FEROMONIO_INICIAL,
    ACO_PURO_NUM_FORMIGAS,
    ACO_PURO_NUM_ITERACOES,
    ACO_PURO_Q,
    ACO_PURO_RHO,
    ACO_PURO_SEED_MAPA,
    NUM_EXECUCOES,
    PERIMETRO,
    TAMANHOS_CIDADES_PURO,
)


def inicializar_feromonios_puro(
    n: int,
    feromonio_inicial: float = ACO_PURO_FEROMONIO_INICIAL,
) -> list[list[float]]:
    """Inicializa a matriz de feromônios com um valor base."""
    return [[feromonio_inicial] * n for _ in range(n)]


def escolher_proxima_cidade_roleta(
    atual: int,
    nao_visitadas: set[int],
    feromonios: list[list[float]],
    distancias: list[list[float]],
    alpha: float = ACO_PURO_ALPHA,
    beta: float = ACO_PURO_BETA,
) -> int:
    """Escolhe a próxima cidade baseada na probabilidade (roleta manual)."""
    probabilidades = []
    soma_total = 0.0

    for cidade in nao_visitadas:
        feromonio = feromonios[atual][cidade]
        visibilidade = 1.0 / distancias[atual][cidade]
        atratividade = (feromonio**alpha) * (visibilidade**beta)
        probabilidades.append((cidade, atratividade))
        soma_total += atratividade

    limite = random.uniform(0, soma_total)
    acumulado = 0.0
    for cidade, prob in probabilidades:
        acumulado += prob
        if acumulado >= limite:
            return cidade

    return probabilidades[-1][0]


def construir_rota_puro(
    cidade_inicial: int,
    n: int,
    feromonios: list[list[float]],
    distancias: list[list[float]],
    alpha: float = ACO_PURO_ALPHA,
    beta: float = ACO_PURO_BETA,
) -> list[int]:
    """Constrói uma rota completa para uma única formiga."""
    rota = [cidade_inicial]
    nao_visitadas = set(range(n))
    nao_visitadas.remove(cidade_inicial)

    while nao_visitadas:
        atual = rota[-1]
        proxima = escolher_proxima_cidade_roleta(
            atual,
            nao_visitadas,
            feromonios,
            distancias,
            alpha=alpha,
            beta=beta,
        )
        rota.append(proxima)
        nao_visitadas.remove(proxima)

    return rota


def atualizar_feromonios_puro(
    feromonios: list[list[float]],
    rotas_com_distancias: list[tuple[list[int], float]],
    n: int,
    rho: float = ACO_PURO_RHO,
    q: float = ACO_PURO_Q,
) -> None:
    """Evapora os feromônios antigos e deposita os novos."""
    for i in range(n):
        for j in range(n):
            feromonios[i][j] *= 1.0 - rho

    for rota, distancia in rotas_com_distancias:
        deposito = q / distancia
        for i in range(len(rota)):
            origem = rota[i]
            destino = rota[(i + 1) % len(rota)]
            feromonios[origem][destino] += deposito
            feromonios[destino][origem] += deposito


def executar_aco_puro(
    tamanhos_cidades: list[int] | None = None,
    num_execucoes: int = NUM_EXECUCOES,
    num_formigas: int = ACO_PURO_NUM_FORMIGAS,
    num_iteracoes: int = ACO_PURO_NUM_ITERACOES,
    alpha: float = ACO_PURO_ALPHA,
    beta: float = ACO_PURO_BETA,
    rho: float = ACO_PURO_RHO,
    q: float = ACO_PURO_Q,
    feromonio_inicial: float = ACO_PURO_FEROMONIO_INICIAL,
    perimetro: int = PERIMETRO,
    seed_mapa: int = ACO_PURO_SEED_MAPA,
) -> dict[int, list[dict]]:
    """Executa o experimento do ACO puro preservando o comportamento original."""
    if tamanhos_cidades is None:
        tamanhos_cidades = list(TAMANHOS_CIDADES_PURO)

    print("Iniciando o algoritmo ACO Puro...\n")
    resultados_por_tamanho: dict[int, list[dict]] = {}

    for num_cidades in tamanhos_cidades:
        print("=" * 60)
        print(f"TESTANDO PARA {num_cidades} CIDADES")
        print("=" * 60)

        cidades = gerar_cidades(num_cidades, seed=seed_mapa, perimetro=perimetro)
        distancias = gerar_matriz_distancias(cidades, arredondar=False, distancia_minima=0.01)

        # Remove a seed fixa para que cada execução seja independente (comportamento original)
        random.seed()

        resultados_execucoes = []
        for execucao in range(num_execucoes):
            feromonios = inicializar_feromonios_puro(num_cidades, feromonio_inicial)
            melhor_rota_global = None
            melhor_distancia_global = float("inf")

            for _ in range(num_iteracoes):
                rotas_iteracao = []

                for _ in range(num_formigas):
                    cidade_inicial = random.randint(0, num_cidades - 1)
                    rota = construir_rota_puro(
                        cidade_inicial,
                        num_cidades,
                        feromonios,
                        distancias,
                        alpha=alpha,
                        beta=beta,
                    )
                    distancia = calcular_distancia_rota(rota, distancias)
                    rotas_iteracao.append((rota, distancia))

                    if distancia < melhor_distancia_global:
                        melhor_distancia_global = distancia
                        melhor_rota_global = rota

                atualizar_feromonios_puro(
                    feromonios,
                    rotas_iteracao,
                    num_cidades,
                    rho=rho,
                    q=q,
                )

            resultados_execucoes.append(
                {
                    "melhor_distancia": melhor_distancia_global,
                    "melhor_rota": melhor_rota_global,
                }
            )
            print(
                f"Execução {execucao + 1:02d} | "
                f"Melhor distância encontrada: {melhor_distancia_global:.2f}"
            )
        print("\n")
        resultados_por_tamanho[num_cidades] = resultados_execucoes

    return resultados_por_tamanho
