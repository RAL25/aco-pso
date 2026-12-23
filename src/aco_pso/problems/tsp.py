"""Representação do Problema do Caixeiro-Viajante (TSP).

Fornece a classe `TSPInstance` (com gerenciamento de aleatoriedade isolado via
`random.Random`, armazenamento de coordenadas e matriz de distâncias pré-calculada)
além de funções utilitárias compatíveis com a etapa anterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any

from aco_pso.utils.config import PERIMETRO


@dataclass
class TSPInstance:
    """Instância imutável logicamente do Problema do Caixeiro-Viajante (TSP)."""

    cities: list[tuple[float, float]]
    distance_matrix: list[list[float]] = field(repr=False)
    seed: int | None = None
    perimeter: int = PERIMETRO
    name: str = "tsp_instance"

    @property
    def num_cities(self) -> int:
        return len(self.cities)

    @classmethod
    def generate(
        cls,
        num_cities: int,
        seed: int | None = None,
        perimeter: int = PERIMETRO,
        *,
        name: str | None = None,
        arredondar: bool = False,
        distancia_minima: float | None = None,
    ) -> TSPInstance:
        """Gera uma nova instância TSP usando um gerador `random.Random` isolado."""
        if num_cities < 2:
            raise ValueError("num_cities deve ser pelo menos 2.")
        if perimeter <= 0:
            raise ValueError("perimeter deve ser positivo.")

        rng = random.Random(seed)
        cities = [
            (float(rng.randint(0, perimeter)), float(rng.randint(0, perimeter)))
            for _ in range(num_cities)
        ]
        matrix = gerar_matriz_distancias(
            cities,
            arredondar=arredondar,
            distancia_minima=distancia_minima,
        )
        return cls(
            cities=cities,
            distance_matrix=matrix,
            seed=seed,
            perimeter=perimeter,
            name=name or f"tsp_{num_cities}_seed_{seed}",
        )

    @classmethod
    def from_coordinates(
        cls,
        cities: list[tuple[float, float]],
        *,
        name: str = "custom_tsp",
        seed: int | None = None,
        perimeter: int = PERIMETRO,
        arredondar: bool = False,
        distancia_minima: float | None = None,
    ) -> TSPInstance:
        """Constrói uma instância TSP a partir de coordenadas fornecidas."""
        if len(cities) < 2:
            raise ValueError("Uma instância TSP requer pelo menos 2 cidades.")
        normalized = [(float(x), float(y)) for x, y in cities]
        matrix = gerar_matriz_distancias(
            normalized,
            arredondar=arredondar,
            distancia_minima=distancia_minima,
        )
        return cls(
            cities=normalized,
            distance_matrix=matrix,
            seed=seed,
            perimeter=perimeter,
            name=name,
        )

    def distance(self, city_a: int, city_b: int) -> float:
        """Retorna a distância pré-calculada entre duas cidades."""
        return self.distance_matrix[city_a][city_b]

    def route_length(self, route: list[int]) -> float:
        """Calcula o comprimento total de uma rota cíclica."""
        return calcular_distancia_rota(route, self.distance_matrix)

    def is_valid_route(self, route: list[int]) -> bool:
        """Verifica se a rota visita exatamente todas as cidades uma única vez."""
        return len(route) == self.num_cities and set(route) == set(range(self.num_cities))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_cities": self.num_cities,
            "seed": self.seed,
            "perimeter": self.perimeter,
            "cities": [[x, y] for x, y in self.cities],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TSPInstance:
        cities = [(float(p[0]), float(p[1])) for p in data["cities"]]
        return cls.from_coordinates(
            cities,
            name=data.get("name", "loaded_tsp"),
            seed=data.get("seed"),
            perimeter=int(data.get("perimeter", PERIMETRO)),
        )


def gerar_cidades(
    n: int,
    seed: int | None = None,
    perimetro: int = PERIMETRO,
) -> list[tuple[int, int]]:
    """Gera coordenadas aleatórias (x, y) para N cidades com gerador isolado."""
    rng = random.Random(seed)
    return [(rng.randint(0, perimetro), rng.randint(0, perimetro)) for _ in range(n)]


def gerar_matriz_distancias(
    cidades: list[tuple[float, float]] | list[tuple[int, int]],
    *,
    arredondar: bool = False,
    distancia_minima: float | None = None,
) -> list[list[float]]:
    """Calcula a matriz simétrica de distâncias euclidianas entre todas as cidades."""
    n = len(cidades)
    matriz = [[0.0] * n for _ in range(n)]

    for i in range(n):
        x1, y1 = cidades[i]
        for j in range(i + 1, n):
            x2, y2 = cidades[j]
            distancia = math.hypot(x1 - x2, y1 - y2)
            if arredondar:
                distancia = round(distancia, 2)
                minimo = distancia_minima if distancia_minima is not None else 0.01
                if distancia == 0:
                    distancia = minimo
            elif distancia_minima is not None and distancia <= 0:
                distancia = distancia_minima
            matriz[i][j] = distancia
            matriz[j][i] = distancia
    return matriz


def calcular_distancia_rota(rota: list[int], distancias: list[list[float]]) -> float:
    """Calcula a distância total de uma rota cíclica (incluindo retorno à origem)."""
    n = len(rota)
    if n == 0:
        return 0.0
    total = 0.0
    for i in range(n):
        total += distancias[rota[i]][rota[(i + 1) % n]]
    return total
