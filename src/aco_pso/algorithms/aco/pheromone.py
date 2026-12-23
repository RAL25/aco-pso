"""Gerenciamento da matriz de feromônios para o ACO."""

from __future__ import annotations

from collections.abc import Sequence


class PheromoneMatrix:
    """Representa e gerencia a matriz de feromônios simétrica do ACO."""

    def __init__(
        self,
        num_cities: int,
        initial_value: float = 0.1,
        *,
        min_pheromone: float = 1e-12,
        max_pheromone: float | None = None,
        diagonal_zero: bool = False,
    ) -> None:
        if num_cities < 2:
            raise ValueError("num_cities deve ser pelo menos 2.")
        if initial_value <= 0:
            raise ValueError("initial_value deve ser positivo.")

        self.num_cities = num_cities
        self.initial_value = initial_value
        self.min_pheromone = min_pheromone
        self.max_pheromone = max_pheromone
        self.diagonal_zero = diagonal_zero
        self.matrix: list[list[float]] = self._build_initial()

    def _build_initial(self) -> list[list[float]]:
        if self.diagonal_zero:
            return [
                [0.0 if i == j else self.initial_value for j in range(self.num_cities)]
                for i in range(self.num_cities)
            ]
        return [[self.initial_value] * self.num_cities for _ in range(self.num_cities)]

    def reset(self) -> None:
        """Reinicializa a matriz de feromônios para o valor inicial."""
        self.matrix = self._build_initial()

    def get(self, origin: int, destination: int) -> float:
        return self.matrix[origin][destination]

    def evaporate(self, rho: float) -> None:
        """Aplica evaporação (1 - rho) a todas as arestas."""
        if not (0.0 <= rho <= 1.0):
            raise ValueError("rho deve estar no intervalo [0, 1].")
        factor = 1.0 - rho
        for i in range(self.num_cities):
            row = self.matrix[i]
            for j in range(self.num_cities):
                if self.diagonal_zero and i == j:
                    continue
                val = row[j] * factor
                if val < self.min_pheromone:
                    val = self.min_pheromone
                row[j] = val

    def deposit(self, route: Sequence[int], distance: float, q: float) -> None:
        """Deposita feromônio proporcional a Q / distance nas arestas da rota."""
        if distance <= 0 or not route:
            return
        amount = q / distance
        n = len(route)
        for i in range(n):
            origin = route[i]
            dest = route[(i + 1) % n]
            new_val = self.matrix[origin][dest] + amount
            if self.max_pheromone is not None and new_val > self.max_pheromone:
                new_val = self.max_pheromone
            self.matrix[origin][dest] = new_val
            self.matrix[dest][origin] = new_val

    def deposit_all(self, routes: Sequence[tuple[Sequence[int], float]], q: float) -> None:
        """Deposita feromônio para um conjunto de pares (rota, distância)."""
        for route, distance in routes:
            self.deposit(route, distance, q)

    def reinforce_elite(self, route: Sequence[int], distance: float, q: float, weight: float = 1.0) -> None:
        """Reforça a trilha de feromônio de uma solução elite."""
        self.deposit(route, distance, q * weight)

    def copy(self) -> PheromoneMatrix:
        clone = PheromoneMatrix(
            self.num_cities,
            self.initial_value,
            min_pheromone=self.min_pheromone,
            max_pheromone=self.max_pheromone,
            diagonal_zero=self.diagonal_zero,
        )
        clone.matrix = [row[:] for row in self.matrix]
        return clone
