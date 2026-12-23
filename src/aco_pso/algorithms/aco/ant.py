"""Representação de uma formiga e construção probabilística de rotas no ACO."""

from __future__ import annotations

import random

from aco_pso.algorithms.aco.pheromone import PheromoneMatrix
from aco_pso.problems.tsp import TSPInstance


class Ant:
    """Agente formiga responsável por construir uma rota completa para o TSP."""

    def __init__(self, start_city: int) -> None:
        self.start_city = start_city
        self.route: list[int] = [start_city]
        self.distance: float = 0.0

    @staticmethod
    def transition_probabilities(
        current_city: int,
        unvisited: list[int],
        pheromones: PheromoneMatrix,
        distance_matrix: list[list[float]],
        alpha: float,
        beta: float,
    ) -> list[float]:
        """Calcula as probabilidades normalizadas de transição para cidades não visitadas."""
        attractiveness: list[float] = []
        for candidate in unvisited:
            tau = pheromones.get(current_city, candidate)
            dist = distance_matrix[current_city][candidate]
            eta = 1.0 / dist if dist > 0 else 1e4
            attractiveness.append((tau**alpha) * (eta**beta))

        total = sum(attractiveness)
        if total <= 0.0 or not (total < float("inf")):
            uniform = 1.0 / len(unvisited)
            return [uniform] * len(unvisited)
        return [a / total for a in attractiveness]

    def construct_route(
        self,
        instance: TSPInstance,
        pheromones: PheromoneMatrix,
        alpha: float,
        beta: float,
        rng: random.Random,
    ) -> list[int]:
        """Constrói uma rota completa visitando todas as cidades uma única vez."""
        n = instance.num_cities
        unvisited = [city for city in range(n) if city != self.start_city]
        self.route = [self.start_city]
        current = self.start_city

        while unvisited:
            probs = self.transition_probabilities(
                current,
                unvisited,
                pheromones,
                instance.distance_matrix,
                alpha,
                beta,
            )
            next_city = rng.choices(unvisited, weights=probs, k=1)[0]
            self.route.append(next_city)
            unvisited.remove(next_city)
            current = next_city

        self.distance = instance.route_length(self.route)
        return self.route
