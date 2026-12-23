"""Representação e utilitários do Problema do Caixeiro-Viajante (TSP)."""

import math
import random

from aco_pso.utils.config import PERIMETRO


def gerar_cidades(
    n: int,
    seed: int | None = None,
    perimetro: int = PERIMETRO,
) -> list[tuple[int, int]]:
    """Gera coordenadas aleatórias (x, y) para N cidades dentro do perímetro."""
    if seed is not None:
        random.seed(seed)
    return [(random.randint(0, perimetro), random.randint(0, perimetro)) for _ in range(n)]


def gerar_matriz_distancias(
    cidades: list[tuple[int, int]],
    *,
    arredondar: bool = False,
    distancia_minima: float | None = None,
) -> list[list[float]]:
    """Calcula a matriz de distâncias euclidianas entre todas as cidades.

    Args:
        cidades: Lista de coordenadas (x, y).
        arredondar: Quando True, arredonda para 2 casas decimais e aplica mínimo 0.01
            (comportamento de program.py / program-modificado1.py).
        distancia_minima: Valor mínimo opcional para distâncias iguais a zero
            (ex.: 0.01 em aco-puro.py). Quando None e arredondar=False, preserva o
            cálculo exato com math.hypot (program-modificado2.py).
    """
    n = len(cidades)
    matriz = [[0.0] * n for _ in range(n)]

    if arredondar:
        for i in range(n):
            for j in range(i + 1, n):
                x1, y1 = cidades[i]
                x2, y2 = cidades[j]
                distancia = round(math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2), 2)
                if distancia == 0:
                    distancia = distancia_minima if distancia_minima is not None else 0.01
                matriz[i][j] = distancia
                matriz[j][i] = distancia
        return matriz

    for i in range(n):
        for j in range(n):
            if i != j:
                x1, y1 = cidades[i]
                x2, y2 = cidades[j]
                distancia = math.hypot(x1 - x2, y1 - y2)
                if distancia_minima is not None and distancia <= 0:
                    distancia = distancia_minima
                matriz[i][j] = distancia
    return matriz


def calcular_distancia_rota(rota: list[int], distancias: list[list[float]]) -> float:
    """Calcula a distância total de uma rota cíclica (incluindo retorno à origem)."""
    total = 0.0
    n = len(rota)
    for i in range(n):
        total += distancias[rota[i]][rota[(i + 1) % n]]
    return total
