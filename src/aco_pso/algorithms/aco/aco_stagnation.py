"""Implementações do ACO com critério de parada por estagnação.

Preserva:
- A versão principal de `legacy/program-modificado2.py` (`executar_aco`).
- A variante clássica de `legacy/program.py`, `legacy/program-modificado.py` e
  `legacy/program-modificado1.py` (`executar_aco_classico`).
"""

import random
import time

from aco_pso.problems.tsp import calcular_distancia_rota
from aco_pso.utils.config import (
    FEROMONIO_INICIAL,
    MAX_ITERACOES,
    NUM_FORMIGAS_PADRAO,
    USAR_UMA_FORMIGA_POR_CIDADE,
    X_SEM_MELHORA,
)


def inicializar_feromonios(
    n: int,
    feromonio_inicial: float = FEROMONIO_INICIAL,
    *,
    diagonal_zero: bool = False,
) -> list[list[float]]:
    """Inicializa a matriz de feromônios."""
    if diagonal_zero:
        return [
            [0.0 if i == j else feromonio_inicial for j in range(n)]
            for i in range(n)
        ]
    return [[feromonio_inicial] * n for _ in range(n)]


def construir_rota(
    cidade_inicial: int,
    distancias: list[list[float]],
    feromonios: list[list[float]],
    alpha: float,
    beta: float,
) -> list[int]:
    """Constrói uma rota completa (comportamento de program-modificado2.py)."""
    n = len(distancias)
    nao_visitadas = list(range(n))
    nao_visitadas.remove(cidade_inicial)
    rota = [cidade_inicial]

    cidade_atual = cidade_inicial
    while nao_visitadas:
        atratividades = []
        for proxima in nao_visitadas:
            tau = feromonios[cidade_atual][proxima]
            dist = distancias[cidade_atual][proxima]
            eta = 1.0 / dist if dist > 0 else 0.0001
            atratividades.append((tau**alpha) * (eta**beta))

        soma = sum(atratividades)
        if soma == 0:
            proxima_cidade = random.choice(nao_visitadas)
        else:
            probs = [a / soma for a in atratividades]
            proxima_cidade = random.choices(nao_visitadas, weights=probs, k=1)[0]

        rota.append(proxima_cidade)
        nao_visitadas.remove(proxima_cidade)
        cidade_atual = proxima_cidade

    return rota


def executar_aco(
    distancias: list[list[float]],
    seed: int,
    alpha: float,
    beta: float,
    rho: float,
    q: float,
    num_formigas: int = NUM_FORMIGAS_PADRAO,
    *,
    x_sem_melhora: int = X_SEM_MELHORA,
    max_iteracoes: int = MAX_ITERACOES,
    feromonio_inicial: float = FEROMONIO_INICIAL,
) -> dict:
    """Executa o ACO com critério de parada por estagnação (program-modificado2.py)."""
    random.seed(seed)
    n = len(distancias)
    feromonios = inicializar_feromonios(n, feromonio_inicial=feromonio_inicial, diagonal_zero=False)

    melhor_rota_global = None
    melhor_distancia_global = float("inf")
    iteracoes_sem_melhoria = 0
    iteracao = 0
    historico_convergencia = []

    inicio = time.perf_counter()

    while iteracoes_sem_melhoria < x_sem_melhora and iteracao < max_iteracoes:
        rotas = []
        comprimentos = []

        for _ in range(num_formigas):
            cidade_ini = random.randint(0, n - 1)
            rota = construir_rota(cidade_ini, distancias, feromonios, alpha, beta)
            comp = calcular_distancia_rota(rota, distancias)
            rotas.append(rota)
            comprimentos.append(comp)

        melhor_da_rodada = min(comprimentos)
        if melhor_da_rodada < melhor_distancia_global:
            melhor_distancia_global = melhor_da_rodada
            melhor_rota_global = rotas[comprimentos.index(melhor_da_rodada)]
            iteracoes_sem_melhoria = 0
        else:
            iteracoes_sem_melhoria += 1

        historico_convergencia.append(melhor_distancia_global)

        for i in range(n):
            for j in range(n):
                feromonios[i][j] *= 1.0 - rho

        for r, comp in zip(rotas, comprimentos):
            deposito = q / comp
            for i in range(len(r)):
                o, d = r[i], r[(i + 1) % len(r)]
                feromonios[o][d] += deposito
                feromonios[d][o] += deposito

        iteracao += 1

    tempo_execucao = time.perf_counter() - inicio

    return {
        "melhor_distancia": melhor_distancia_global,
        "melhor_rota": melhor_rota_global,
        "historico": historico_convergencia,
        "tempo": tempo_execucao,
        "iteracoes": iteracao,
    }


# ============================================================
# Variante clássica (program.py / program-modificado.py / program-modificado1.py)
# ============================================================
def calcular_atratividade(
    cidade_atual: int,
    proxima_cidade: int,
    feromonios: list[list[float]],
    distancias: list[list[float]],
    alpha: float,
    beta: float,
) -> float:
    """Calcula a atratividade tau^alpha * eta^beta entre duas cidades."""
    feromonio = feromonios[cidade_atual][proxima_cidade]
    visibilidade = 1 / distancias[cidade_atual][proxima_cidade]
    return (feromonio**alpha) * (visibilidade**beta)


def escolher_proxima_cidade_probabilistica(
    cidade_atual: int,
    cidades_nao_visitadas: list[int],
    feromonios: list[list[float]],
    distancias: list[list[float]],
    alpha: float,
    beta: float,
) -> int:
    """Escolhe a próxima cidade usando random.choices com pesos de atratividade."""
    pesos = [
        calcular_atratividade(
            cidade_atual,
            cidade,
            feromonios,
            distancias,
            alpha,
            beta,
        )
        for cidade in cidades_nao_visitadas
    ]
    return random.choices(cidades_nao_visitadas, weights=pesos, k=1)[0]


def construir_rota_classica(
    cidade_inicial: int,
    feromonios: list[list[float]],
    distancias: list[list[float]],
    alpha: float,
    beta: float,
) -> list[int]:
    """Constrói uma rota completa (comportamento de program.py / program-modificado1.py)."""
    n = len(distancias)
    rota = [cidade_inicial]
    cidades_nao_visitadas = list(range(n))
    cidades_nao_visitadas.remove(cidade_inicial)

    while cidades_nao_visitadas:
        cidade_atual = rota[-1]
        proxima_cidade = escolher_proxima_cidade_probabilistica(
            cidade_atual,
            cidades_nao_visitadas,
            feromonios,
            distancias,
            alpha,
            beta,
        )
        rota.append(proxima_cidade)
        cidades_nao_visitadas.remove(proxima_cidade)

    return rota


def atualizar_feromonios_classico(
    feromonios: list[list[float]],
    rotas: list[list[int]],
    distancias: list[list[float]],
    rho: float,
    q: float,
) -> None:
    """Evapora (fora da diagonal) e deposita feromônios nas arestas visitadas."""
    n = len(feromonios)

    for i in range(n):
        for j in range(n):
            if i != j:
                feromonios[i][j] *= 1 - rho

    for rota in rotas:
        distancia_rota = calcular_distancia_rota(rota, distancias)
        deposito = q / distancia_rota
        for i in range(len(rota)):
            origem = rota[i]
            destino = rota[(i + 1) % len(rota)]
            feromonios[origem][destino] += deposito
            feromonios[destino][origem] += deposito


def executar_aco_classico(
    distancias: list[list[float]],
    seed: int,
    alpha: float,
    beta: float,
    rho: float,
    q: float,
    *,
    usar_uma_formiga_por_cidade: bool = USAR_UMA_FORMIGA_POR_CIDADE,
    num_formigas: int = NUM_FORMIGAS_PADRAO,
    x_sem_melhora: int = X_SEM_MELHORA,
    max_iteracoes: int = MAX_ITERACOES,
    feromonio_inicial: float = FEROMONIO_INICIAL,
) -> dict:
    """Executa o ACO preservando o comportamento de program.py / program-modificado1.py."""
    random.seed(seed)

    n = len(distancias)
    feromonios = inicializar_feromonios(n, feromonio_inicial=feromonio_inicial, diagonal_zero=True)

    qtd_formigas = n if usar_uma_formiga_por_cidade else num_formigas

    melhor_rota_global = None
    melhor_distancia_global = float("inf")
    iteracoes_sem_melhoria = 0
    iteracao = 0

    historico_melhor = []
    historico_media = []

    inicio = time.perf_counter()

    while iteracoes_sem_melhoria < x_sem_melhora and iteracao < max_iteracoes:
        rotas = []
        distancias_rotas = []

        for formiga in range(qtd_formigas):
            cidade_inicial = formiga % n
            rota = construir_rota_classica(
                cidade_inicial,
                feromonios,
                distancias,
                alpha,
                beta,
            )
            distancia_rota = calcular_distancia_rota(rota, distancias)
            rotas.append(rota)
            distancias_rotas.append(distancia_rota)

        melhor_distancia_iteracao = min(distancias_rotas)
        indice_melhor = distancias_rotas.index(melhor_distancia_iteracao)
        melhor_rota_iteracao = rotas[indice_melhor]

        if melhor_distancia_iteracao < melhor_distancia_global:
            melhor_distancia_global = melhor_distancia_iteracao
            melhor_rota_global = melhor_rota_iteracao[:]
            iteracoes_sem_melhoria = 0
        else:
            iteracoes_sem_melhoria += 1

        media_iteracao = sum(distancias_rotas) / len(distancias_rotas)
        historico_melhor.append(melhor_distancia_global)
        historico_media.append(media_iteracao)

        atualizar_feromonios_classico(feromonios, rotas, distancias, rho, q)
        iteracao += 1

    tempo_execucao = time.perf_counter() - inicio

    return {
        "melhor_rota": melhor_rota_global,
        "melhor_distancia": melhor_distancia_global,
        "tempo": tempo_execucao,
        "iteracoes": iteracao,
        "historico_melhor": historico_melhor,
        "historico_media": historico_media,
    }
