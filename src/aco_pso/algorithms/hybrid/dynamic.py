"""Estratégia híbrida experimental 1: Otimização Dinâmica Online (Dynamic ACO-PSO).

Durante a execução do ACO, um enxame PSO leve ajusta continuamente os parâmetros
(alpha, beta, rho, q) em janelas periódicas com base no progresso da busca,
sem reiniciar a matriz de feromônios acumulada.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import random
import time
from typing import Any

from aco_pso.algorithms.aco.ant import Ant
from aco_pso.algorithms.aco.pheromone import PheromoneMatrix
from aco_pso.algorithms.aco.solver import ACOConfig, ACOResult
from aco_pso.algorithms.pso.particle import Particle, VariableSpec
from aco_pso.algorithms.pso.pso import PSOConfig, PSOResult, ParticleSwarmOptimization, compute_swarm_diversity
from aco_pso.algorithms.hybrid.aco_pso import HybridResult
from aco_pso.problems.tsp import TSPInstance
from aco_pso.utils.config import ALPHA_BOUNDS, BETA_BOUNDS, Q_BOUNDS, RHO_BOUNDS


DYNAMIC_SEARCH_SPACE: tuple[VariableSpec, ...] = (
    VariableSpec("alpha", ALPHA_BOUNDS[0], ALPHA_BOUNDS[1], is_discrete=False),
    VariableSpec("beta", BETA_BOUNDS[0], BETA_BOUNDS[1], is_discrete=False),
    VariableSpec("rho", RHO_BOUNDS[0], RHO_BOUNDS[1], is_discrete=False),
    VariableSpec("q", Q_BOUNDS[0], Q_BOUNDS[1], is_discrete=False),
)


@dataclass
class DynamicHybridConfig:
    """Configuração da estratégia híbrida com adaptação dinâmica de parâmetros."""

    num_ants: int = 20
    initial_pheromone: float = 0.1
    max_iterations: int = 300
    stagnation_limit: int | None = 50
    adaptation_interval: int = 10
    swarm_size: int = 6
    pso_w: float = 0.7
    pso_c1: float = 1.5
    pso_c2: float = 1.5
    elitist_weight: float = 0.5
    seed: int | None = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicHybridConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class DynamicHybridACOPSO:
    """ACO com ajuste dinâmico online dos parâmetros (alpha, beta, rho, q) via PSO."""

    def __init__(
        self,
        config: DynamicHybridConfig | None = None,
        search_space: tuple[VariableSpec, ...] = DYNAMIC_SEARCH_SPACE,
    ) -> None:
        self.config = config or DynamicHybridConfig()
        self.search_space = search_space

    def solve(
        self,
        instance: TSPInstance,
        *,
        seed: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> HybridResult:
        """Executa o ACO enquanto o PSO adapta parâmetros a cada janela de iterações."""
        effective_seed = seed if seed is not None else self.config.seed
        aco_rng = random.Random(effective_seed)
        pso_rng = random.Random((effective_seed or 0) + 7919)

        pso_cfg = PSOConfig(
            num_particles=max(2, self.config.swarm_size),
            max_iterations=max(1, self.config.max_iterations // max(1, self.config.adaptation_interval)),
            stagnation_limit=None,
            inertia_strategy="linear_decay",
            w_start=self.config.pso_w,
            w_end=0.35,
            c1=self.config.pso_c1,
            c2=self.config.pso_c2,
            seed=(effective_seed or 0) + 7919,
        )
        pso_helper = ParticleSwarmOptimization(self.search_space, pso_cfg)
        swarm: list[Particle] = pso_helper._initialize_swarm(pso_rng)

        gbest_pos: dict[str, float] = dict(swarm[0].position)
        gbest_decoded: dict[str, float | int] = swarm[0].decoded_position()
        gbest_fitness = float("inf")

        pso_hist_best: list[float] = []
        pso_hist_mean: list[float] = []
        pso_hist_div: list[float] = []
        param_trajectory: list[dict[str, Any]] = []

        pheromones = PheromoneMatrix(instance.num_cities, self.config.initial_pheromone)

        best_route: list[int] = []
        best_distance = float("inf")
        history_best: list[float] = []
        history_mean: list[float] = []

        stagnation_counter = 0
        iteration = 0
        evaluations = 0
        pso_updates = 0
        particle_idx = 0
        window_best = float("inf")
        window_means: list[float] = []
        stopped_by = "max_iterations"
        start_time = time.perf_counter()

        active_particle = swarm[particle_idx]
        active_params = active_particle.decoded_position()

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

            alpha = float(active_params["alpha"])
            beta = float(active_params["beta"])
            rho = float(active_params["rho"])
            q = float(active_params["q"])

            iteration_solutions: list[tuple[list[int], float]] = []
            iter_best_route: list[int] = []
            iter_best_dist = float("inf")
            dist_sum = 0.0

            for _ in range(self.config.num_ants):
                start_city = aco_rng.randint(0, instance.num_cities - 1)
                ant = Ant(start_city)
                route = ant.construct_route(instance, pheromones, alpha, beta, aco_rng)
                dist = ant.distance
                evaluations += 1
                dist_sum += dist
                iteration_solutions.append((route, dist))
                if dist < iter_best_dist:
                    iter_best_dist = dist
                    iter_best_route = route

            if iter_best_dist < best_distance:
                best_distance = iter_best_dist
                best_route = iter_best_route[:]
                stagnation_counter = 0
            else:
                stagnation_counter += 1

            mean_dist = dist_sum / len(iteration_solutions)
            history_best.append(best_distance)
            history_mean.append(mean_dist)
            window_best = min(window_best, iter_best_dist)
            window_means.append(mean_dist)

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

            # Ao fim da janela, avalia a partícula ativa e atualiza o enxame se completou um ciclo
            if iteration % max(1, self.config.adaptation_interval) == 0:
                # Fitness da janela combina melhor distância da janela + média da janela
                window_fitness = 0.7 * window_best + 0.3 * (sum(window_means) / len(window_means))
                active_particle.fitness = window_fitness
                active_particle.update_pbest()

                if window_fitness < gbest_fitness:
                    gbest_fitness = window_fitness
                    gbest_pos = dict(active_particle.position)
                    gbest_decoded = active_particle.decoded_position()

                param_trajectory.append(
                    {
                        "iteration": iteration,
                        "window_fitness": window_fitness,
                        **active_params,
                    }
                )

                particle_idx += 1
                if particle_idx >= len(swarm):
                    pso_updates += 1
                    w = pso_helper._inertia_weight(pso_updates - 1)
                    for p in swarm:
                        pso_helper.update_velocity(p, gbest_pos, w, pso_rng)
                        pso_helper.update_position(p)
                    pso_hist_best.append(gbest_fitness)
                    valid_fits = [p.fitness for p in swarm if p.fitness < float("inf")]
                    pso_hist_mean.append(
                        sum(valid_fits) / len(valid_fits) if valid_fits else gbest_fitness
                    )
                    pso_hist_div.append(compute_swarm_diversity(swarm))
                    particle_idx = 0

                active_particle = swarm[particle_idx]
                active_params = active_particle.decoded_position()
                window_best = float("inf")
                window_means = []

            if on_progress is not None:
                on_progress(
                    {
                        "phase": "dynamic_hybrid",
                        "iteration": iteration,
                        "max_iterations": self.config.max_iterations,
                        "current_distance": iter_best_dist,
                        "mean_distance": mean_dist,
                        "best_distance": best_distance,
                        "best_route": best_route,
                        "active_params": dict(active_params),
                        "best_params": dict(gbest_decoded),
                        "stagnation_counter": stagnation_counter,
                        "elapsed_time": time.perf_counter() - start_time,
                    }
                )

        elapsed = time.perf_counter() - start_time
        if not pso_hist_best:
            pso_hist_best.append(best_distance)
            pso_hist_mean.append(best_distance)
            pso_hist_div.append(compute_swarm_diversity(swarm))

        best_aco_cfg = ACOConfig(
            alpha=float(gbest_decoded["alpha"]),
            beta=float(gbest_decoded["beta"]),
            rho=float(gbest_decoded["rho"]),
            q=float(gbest_decoded["q"]),
            num_ants=self.config.num_ants,
            initial_pheromone=self.config.initial_pheromone,
            max_iterations=self.config.max_iterations,
            stagnation_limit=self.config.stagnation_limit,
            seed=effective_seed,
            elitist_weight=self.config.elitist_weight,
        )

        pso_result = PSOResult(
            best_position=gbest_pos,
            best_decoded={**gbest_decoded, "num_ants": self.config.num_ants},
            best_fitness=gbest_fitness if gbest_fitness < float("inf") else best_distance,
            history_best=pso_hist_best,
            history_mean=pso_hist_mean,
            history_diversity=pso_hist_div,
            iterations=max(1, pso_updates),
            evaluations=len(param_trajectory),
            cache_hits=0,
            elapsed_time=0.0,
            stopped_by=stopped_by,
            config={
                **self.config.to_dict(),
                "parameter_trajectory": param_trajectory,
            },
        )

        aco_result = ACOResult(
            best_route=best_route,
            best_distance=best_distance,
            history_best=history_best,
            history_mean=history_mean,
            iterations=iteration,
            evaluations=evaluations,
            elapsed_time=elapsed,
            stopped_by=stopped_by,
            parameters=best_aco_cfg.to_dict(),
        )

        return HybridResult(
            strategy="aco_pso_dynamic",
            pso_result=pso_result,
            best_aco_config=best_aco_cfg,
            final_aco_result=aco_result,
            tuning_evaluations=0,
            total_evaluations=evaluations,
            total_elapsed_time=elapsed,
        )
