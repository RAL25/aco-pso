"""Estratégia híbrida experimental 2: Cooperação Bidirecional (Cooperative ACO-PSO).

Além de otimizar os hiperparâmetros do ACO via PSO, a estratégia mantém um arquivo
elite das melhores rotas encontradas durante a fase do PSO e utiliza essas soluções
para inicializar (warm-start) a matriz de feromônios da busca final do ACO, combinada
com reforço elitista durante a convergência.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import time
from typing import Any

from aco_pso.algorithms.aco.pheromone import PheromoneMatrix
from aco_pso.algorithms.aco.solver import ACOConfig, AntColonyOptimization
from aco_pso.algorithms.hybrid.aco_pso import HybridConfig, HybridResult
from aco_pso.algorithms.pso.particle import DEFAULT_ACO_SEARCH_SPACE, VariableSpec
from aco_pso.algorithms.pso.pso import ParticleSwarmOptimization
from aco_pso.problems.tsp import TSPInstance


@dataclass
class CooperativeHybridConfig(HybridConfig):
    """Configuração da estratégia cooperativa com arquivo elite e warm-start de feromônio."""

    elite_archive_size: int = 5
    warm_start_strength: float = 0.5
    elitist_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        base = super().to_dict()
        base.update(
            {
                "elite_archive_size": self.elite_archive_size,
                "warm_start_strength": self.warm_start_strength,
                "elitist_weight": self.elitist_weight,
            }
        )
        return base


class CooperativeHybridACOPSO:
    """ACO-PSO cooperativo com compartilhamento de soluções elite via feromônio."""

    def __init__(
        self,
        config: CooperativeHybridConfig | None = None,
        search_space: tuple[VariableSpec, ...] = DEFAULT_ACO_SEARCH_SPACE,
    ) -> None:
        self.config = config or CooperativeHybridConfig()
        self.search_space = search_space

    def _build_warm_pheromones(
        self,
        instance: TSPInstance,
        elite_archive: list[tuple[float, list[int]]],
        q: float,
    ) -> PheromoneMatrix:
        """Constrói matriz de feromônio inicial enriquecida com as rotas elite."""
        pm = PheromoneMatrix(instance.num_cities, self.config.initial_pheromone)
        if not elite_archive or self.config.warm_start_strength <= 0.0:
            return pm

        # Deposita com peso decrescente conforme o ranking no arquivo elite
        for rank, (dist, route) in enumerate(elite_archive, start=1):
            weight = self.config.warm_start_strength / rank
            pm.reinforce_elite(route, dist, q, weight=weight)
        return pm

    def solve(
        self,
        instance: TSPInstance,
        *,
        pso_seed: int | None = None,
        validation_seed: int | None = None,
        training_seeds: list[int] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> HybridResult:
        """Executa o PSO coletando rotas elite e transfere o conhecimento ao ACO final."""
        start_time = time.perf_counter()
        seeds = training_seeds or [
            self.config.training_seed_base + i for i in range(self.config.aco_eval_runs)
        ]

        elite_archive: list[tuple[float, list[int]]] = []
        seen_routes: set[tuple[int, ...]] = set()
        tuning_evals = 0

        def record_elite(route: list[int], dist: float) -> None:
            key = tuple(route)
            if not route or key in seen_routes:
                return
            seen_routes.add(key)
            elite_archive.append((dist, route[:]))
            elite_archive.sort(key=lambda item: item[0])
            if len(elite_archive) > self.config.elite_archive_size:
                del elite_archive[self.config.elite_archive_size :]

        def objective(params: dict[str, float | int]) -> float:
            nonlocal tuning_evals
            aco_cfg = ACOConfig(
                alpha=float(params["alpha"]),
                beta=float(params["beta"]),
                rho=float(params["rho"]),
                q=float(params["q"]),
                num_ants=int(round(params["num_ants"])),
                initial_pheromone=self.config.initial_pheromone,
                max_iterations=self.config.aco_eval_max_iterations,
                stagnation_limit=self.config.aco_eval_stagnation_limit,
            )
            solver = AntColonyOptimization(aco_cfg)
            distances: list[float] = []
            for s in seeds:
                res = solver.solve(instance, seed=s)
                distances.append(res.best_distance)
                tuning_evals += res.evaluations
                record_elite(res.best_route, res.best_distance)
            return sum(distances) / len(distances)

        effective_pso_seed = pso_seed if pso_seed is not None else self.config.pso_seed
        pso = ParticleSwarmOptimization(self.search_space, self.config.pso_config)
        pso_result = pso.optimize(
            objective,
            seed=effective_pso_seed,
            on_progress=on_progress,
            should_stop=should_stop,
        )

        best_params = pso_result.best_decoded
        best_aco_config = ACOConfig(
            alpha=float(best_params["alpha"]),
            beta=float(best_params["beta"]),
            rho=float(best_params["rho"]),
            q=float(best_params["q"]),
            num_ants=int(round(best_params["num_ants"])),
            initial_pheromone=self.config.initial_pheromone,
            max_iterations=self.config.aco_final_max_iterations,
            stagnation_limit=self.config.aco_final_stagnation_limit,
            elitist_weight=self.config.elitist_weight,
        )

        warm_pheromones = self._build_warm_pheromones(
            instance,
            elite_archive,
            best_aco_config.q,
        )

        val_seed = validation_seed if validation_seed is not None else self.config.validation_seed_base
        final_solver = AntColonyOptimization(best_aco_config)
        final_aco_result = final_solver.solve(
            instance,
            seed=val_seed,
            initial_pheromones=warm_pheromones,
            on_progress=on_progress,
            should_stop=should_stop,
        )

        # Se alguma solução do arquivo elite for superior à obtida na busca final, preserva-a
        if elite_archive and elite_archive[0][0] < final_aco_result.best_distance:
            final_aco_result.best_distance = elite_archive[0][0]
            final_aco_result.best_route = elite_archive[0][1][:]

        total_time = time.perf_counter() - start_time
        return HybridResult(
            strategy="aco_pso_cooperative",
            pso_result=pso_result,
            best_aco_config=best_aco_config,
            final_aco_result=final_aco_result,
            tuning_evaluations=tuning_evals,
            total_evaluations=tuning_evals + final_aco_result.evaluations,
            total_elapsed_time=total_time,
        )
