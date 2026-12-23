"""Solver refatorado do algoritmo Ant Colony Optimization (ACO)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import random
import time
from typing import Any

from aco_pso.algorithms.aco.ant import Ant
from aco_pso.algorithms.aco.pheromone import PheromoneMatrix
from aco_pso.problems.tsp import TSPInstance
from aco_pso.utils.config import (
    ALFA,
    BETA,
    FEROMONIO_INICIAL,
    MAX_ITERACOES,
    NUM_FORMIGAS_PADRAO,
    Q,
    RHO_FINAL,
    X_SEM_MELHORA,
)


@dataclass
class ACOConfig:
    """Configuração externa completa do algoritmo ACO."""

    alpha: float = ALFA
    beta: float = BETA
    rho: float = RHO_FINAL
    q: float = Q
    num_ants: int = NUM_FORMIGAS_PADRAO
    initial_pheromone: float = FEROMONIO_INICIAL
    max_iterations: int = MAX_ITERACOES
    stagnation_limit: int | None = X_SEM_MELHORA
    seed: int | None = None
    elitist_weight: float = 0.0

    def validate(self) -> None:
        if self.alpha < 0:
            raise ValueError("alpha deve ser >= 0.")
        if self.beta < 0:
            raise ValueError("beta deve ser >= 0.")
        if not (0.0 < self.rho < 1.0):
            raise ValueError("rho deve estar em (0, 1).")
        if self.q <= 0:
            raise ValueError("q deve ser > 0.")
        if self.num_ants < 1:
            raise ValueError("num_ants deve ser >= 1.")
        if self.initial_pheromone <= 0:
            raise ValueError("initial_pheromone deve ser > 0.")
        if self.max_iterations < 1:
            raise ValueError("max_iterations deve ser >= 1.")
        if self.stagnation_limit is not None and self.stagnation_limit < 1:
            raise ValueError("stagnation_limit deve ser >= 1 ou None.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ACOConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ACOResult:
    """Resultado completo de uma execução do algoritmo ACO."""

    best_route: list[int]
    best_distance: float
    history_best: list[float]
    history_mean: list[float]
    iterations: int
    evaluations: int
    elapsed_time: float
    stopped_by: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ProgressCallback = Callable[[dict[str, Any]], None]
StopCheck = Callable[[], bool]


class AntColonyOptimization:
    """Implementação modular do ACO independente de interface."""

    def __init__(self, config: ACOConfig | None = None) -> None:
        self.config = config or ACOConfig()
        self.config.validate()

    def solve(
        self,
        instance: TSPInstance,
        *,
        seed: int | None = None,
        initial_pheromones: PheromoneMatrix | None = None,
        on_progress: ProgressCallback | None = None,
        should_stop: StopCheck | None = None,
        parameter_updater: Callable[[int, dict[str, Any]], dict[str, float] | None] | None = None,
    ) -> ACOResult:
        """Executa o ACO sobre uma instância TSP usando RNG isolado."""
        effective_seed = seed if seed is not None else self.config.seed
        rng = random.Random(effective_seed)

        alpha = self.config.alpha
        beta = self.config.beta
        rho = self.config.rho
        q = self.config.q
        num_ants = self.config.num_ants

        pheromones = (
            initial_pheromones.copy()
            if initial_pheromones is not None
            else PheromoneMatrix(instance.num_cities, self.config.initial_pheromone)
        )

        best_route: list[int] = []
        best_distance = float("inf")
        history_best: list[float] = []
        history_mean: list[float] = []

        stagnation_counter = 0
        iteration = 0
        evaluations = 0
        stopped_by = "max_iterations"
        start_time = time.perf_counter()

        while iteration < self.config.max_iterations:
            if should_stop is not None and should_stop():
                stopped_by = "cancelled"
                break

            if (
                self.config.stagnation_limit is not None
                and stagnation_counter >= self.config.stagnation_limit
            ):
                stopped_by = "stagnation"
                break

            if parameter_updater is not None:
                updated = parameter_updater(
                    iteration,
                    {
                        "best_distance": best_distance,
                        "stagnation_counter": stagnation_counter,
                        "history_best": history_best,
                        "alpha": alpha,
                        "beta": beta,
                        "rho": rho,
                        "q": q,
                        "num_ants": num_ants,
                    },
                )
                if updated:
                    alpha = float(updated.get("alpha", alpha))
                    beta = float(updated.get("beta", beta))
                    rho = float(updated.get("rho", rho))
                    q = float(updated.get("q", q))
                    num_ants = max(1, int(round(updated.get("num_ants", num_ants))))

            iteration_solutions: list[tuple[list[int], float]] = []
            iter_best_route: list[int] = []
            iter_best_distance = float("inf")
            dist_sum = 0.0

            for _ in range(num_ants):
                start_city = rng.randint(0, instance.num_cities - 1)
                ant = Ant(start_city)
                route = ant.construct_route(instance, pheromones, alpha, beta, rng)
                dist = ant.distance
                evaluations += 1
                dist_sum += dist
                iteration_solutions.append((route, dist))

                if dist < iter_best_distance:
                    iter_best_distance = dist
                    iter_best_route = route

            if iter_best_distance < best_distance:
                best_distance = iter_best_distance
                best_route = iter_best_route[:]
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            mean_dist = dist_sum / len(iteration_solutions)
            history_best.append(best_distance)
            history_mean.append(mean_dist)

            pheromones.evaporate(rho)
            pheromones.deposit_all(iteration_solutions, q)
            if self.config.elitist_weight > 0.0 and best_route:
                pheromones.reinforce_elite(
                    best_route,
                    best_distance,
                    q,
                    weight=self.config.elitist_weight,
                )

            iteration += 1

            if on_progress is not None:
                on_progress(
                    {
                        "phase": "aco",
                        "iteration": iteration,
                        "max_iterations": self.config.max_iterations,
                        "current_distance": iter_best_distance,
                        "mean_distance": mean_dist,
                        "best_distance": best_distance,
                        "best_route": best_route,
                        "stagnation_counter": stagnation_counter,
                        "elapsed_time": time.perf_counter() - start_time,
                    }
                )

        elapsed_time = time.perf_counter() - start_time
        return ACOResult(
            best_route=best_route,
            best_distance=best_distance,
            history_best=history_best,
            history_mean=history_mean,
            iterations=iteration,
            evaluations=evaluations,
            elapsed_time=elapsed_time,
            stopped_by=stopped_by,
            parameters={
                "alpha": alpha,
                "beta": beta,
                "rho": rho,
                "q": q,
                "num_ants": num_ants,
                "initial_pheromone": self.config.initial_pheromone,
                "seed": effective_seed,
            },
        )
