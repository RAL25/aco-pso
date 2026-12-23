"""Integração híbrida ACO-PSO: otimização de hiperparâmetros do ACO pelo PSO.

Separa claramente:
1. Etapa de ajuste (tuning) dos parâmetros do ACO via PSO usando sementes de treinamento.
2. Etapa de busca final do ACO utilizando os parâmetros otimizados e sementes de validação.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import time
from typing import Any

from aco_pso.algorithms.aco.aco_stagnation import executar_aco, executar_aco_classico
from aco_pso.algorithms.aco.solver import ACOConfig, ACOResult, AntColonyOptimization
from aco_pso.algorithms.pso.particle import (
    DEFAULT_ACO_SEARCH_SPACE,
    Particula,
    ParticulaClassica,
    VariableSpec,
)
from aco_pso.algorithms.pso.pso import (
    PSOConfig,
    PSOResult,
    ParticleSwarmOptimization,
    executar_pso,
    executar_pso_classico,
)
from aco_pso.problems.tsp import TSPInstance
from aco_pso.utils.config import (
    BETA_MIN_DISCRETO,
    C1,
    C1_CLASSICO,
    C2,
    C2_CLASSICO,
    CHI,
    NA_MIN_DISCRETO,
    NUM_PARTICULAS,
    PSO_CLASSICO_ITERACOES,
    PSO_EXECUCOES_AVALIACAO,
    PSO_ITERACOES,
    PSO_SEED_AVALIACAO,
    W_CLASSICO,
    W_DECAIMENTO,
    W_INICIAL,
)


@dataclass
class HybridConfig:
    """Configuração da abordagem híbrida sequencial ACO-PSO."""

    pso_config: PSOConfig = field(default_factory=PSOConfig)
    aco_eval_max_iterations: int = 200
    aco_eval_stagnation_limit: int | None = 25
    aco_eval_runs: int = 3
    aco_final_max_iterations: int = 500
    aco_final_stagnation_limit: int | None = 50
    initial_pheromone: float = 0.1
    training_seed_base: int = 10000
    validation_seed_base: int = 20000
    pso_seed: int | None = 42

    def to_dict(self) -> dict[str, Any]:
        return {
            "pso_config": self.pso_config.to_dict(),
            "aco_eval_max_iterations": self.aco_eval_max_iterations,
            "aco_eval_stagnation_limit": self.aco_eval_stagnation_limit,
            "aco_eval_runs": self.aco_eval_runs,
            "aco_final_max_iterations": self.aco_final_max_iterations,
            "aco_final_stagnation_limit": self.aco_final_stagnation_limit,
            "initial_pheromone": self.initial_pheromone,
            "training_seed_base": self.training_seed_base,
            "validation_seed_base": self.validation_seed_base,
            "pso_seed": self.pso_seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HybridConfig:
        pso_data = data.get("pso_config", {})
        kwargs = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "pso_config"}
        return cls(pso_config=PSOConfig.from_dict(pso_data), **kwargs)


@dataclass
class HybridResult:
    """Resultado completo separando otimização (PSO) e execução final (ACO)."""

    strategy: str
    pso_result: PSOResult
    best_aco_config: ACOConfig
    final_aco_result: ACOResult
    tuning_evaluations: int
    total_evaluations: int
    total_elapsed_time: float

    @property
    def best_distance(self) -> float:
        return self.final_aco_result.best_distance

    @property
    def best_route(self) -> list[int]:
        return self.final_aco_result.best_route

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "pso_result": self.pso_result.to_dict(),
            "best_aco_config": self.best_aco_config.to_dict(),
            "final_aco_result": self.final_aco_result.to_dict(),
            "tuning_evaluations": self.tuning_evaluations,
            "total_evaluations": self.total_evaluations,
            "total_elapsed_time": self.total_elapsed_time,
        }


class HybridACOPSO:
    """Modelo híbrido padrão: PSO ajusta hiperparâmetros do ACO e depois executa ACO final."""

    def __init__(
        self,
        config: HybridConfig | None = None,
        search_space: tuple[VariableSpec, ...] = DEFAULT_ACO_SEARCH_SPACE,
    ) -> None:
        self.config = config or HybridConfig()
        self.search_space = search_space

    def evaluate_aco_parameters(
        self,
        instance: TSPInstance,
        params: dict[str, float | int],
        *,
        training_seeds: list[int] | None = None,
    ) -> tuple[float, int]:
        """Avalia um conjunto de parâmetros do ACO sobre sementes de treinamento."""
        seeds = training_seeds or [
            self.config.training_seed_base + i for i in range(self.config.aco_eval_runs)
        ]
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
        total_evals = 0
        for s in seeds:
            res = solver.solve(instance, seed=s)
            distances.append(res.best_distance)
            total_evals += res.evaluations

        return sum(distances) / len(distances), total_evals

    def tune_parameters(
        self,
        instance: TSPInstance,
        *,
        pso_seed: int | None = None,
        training_seeds: list[int] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[PSOResult, ACOConfig, int]:
        """Etapa 1: Otimização de parâmetros do ACO via PSO."""
        tuning_route_evals = 0

        def objective(params: dict[str, float | int]) -> float:
            nonlocal tuning_route_evals
            mean_dist, evals = self.evaluate_aco_parameters(
                instance,
                params,
                training_seeds=training_seeds,
            )
            tuning_route_evals += evals
            return mean_dist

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
        )
        return pso_result, best_aco_config, tuning_route_evals

    def run_final_aco(
        self,
        instance: TSPInstance,
        aco_config: ACOConfig,
        *,
        validation_seed: int | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> ACOResult:
        """Etapa 2: Execução final do ACO com os parâmetros otimizados e semente de validação."""
        seed = validation_seed if validation_seed is not None else self.config.validation_seed_base
        solver = AntColonyOptimization(aco_config)
        return solver.solve(
            instance,
            seed=seed,
            on_progress=on_progress,
            should_stop=should_stop,
        )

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
        """Executa o pipeline híbrido completo (ajuste PSO + busca final ACO)."""
        start_time = time.perf_counter()
        pso_result, best_aco_config, tuning_evals = self.tune_parameters(
            instance,
            pso_seed=pso_seed,
            training_seeds=training_seeds,
            on_progress=on_progress,
            should_stop=should_stop,
        )
        final_aco_result = self.run_final_aco(
            instance,
            best_aco_config,
            validation_seed=validation_seed,
            on_progress=on_progress,
            should_stop=should_stop,
        )
        total_time = time.perf_counter() - start_time
        return HybridResult(
            strategy="aco_pso_standard",
            pso_result=pso_result,
            best_aco_config=best_aco_config,
            final_aco_result=final_aco_result,
            tuning_evaluations=tuning_evals,
            total_evaluations=tuning_evals + final_aco_result.evaluations,
            total_elapsed_time=total_time,
        )


# ============================================================
# Funções legadas preservadas para compatibilidade (Etapa 1)
# ============================================================
def avaliar_particula(
    particula: Particula,
    distancias: list[list[float]],
    seed: int = PSO_SEED_AVALIACAO,
    *,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> float:
    resultados = []
    alpha_exec = particula.alpha
    beta_exec = max(BETA_MIN_DISCRETO, int(round(particula.beta)))
    rho_exec = particula.rho
    q_exec = particula.q
    na_exec = max(NA_MIN_DISCRETO, int(round(particula.na)))

    for i in range(num_execucoes_avaliacao):
        resultado = executar_aco(
            distancias,
            seed + i,
            alpha_exec,
            beta_exec,
            rho_exec,
            q_exec,
            na_exec,
        )
        resultados.append(resultado["melhor_distancia"])

    fitness = sum(resultados) / len(resultados)
    particula.fitness = fitness
    return fitness


def extrair_parametros_otimizados(config_otima: dict) -> dict:
    beta_ot = max(BETA_MIN_DISCRETO, int(round(config_otima["beta"])))
    na_ot = max(NA_MIN_DISCRETO, int(round(config_otima["na"])))
    return {
        "alpha": config_otima["alpha"],
        "beta": beta_ot,
        "rho": config_otima["rho"],
        "q": config_otima["q"],
        "na": na_ot,
    }


def otimizar_parametros_aco_com_pso(
    distancias: list[list[float]],
    n_cidades: int,
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_ITERACOES,
    w_inicial: float = W_INICIAL,
    w_decaimento: float = W_DECAIMENTO,
    c1: float = C1,
    c2: float = C2,
    chi: float = CHI,
    seed_avaliacao: int = PSO_SEED_AVALIACAO,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> dict:
    def _avaliar(particula: Particula) -> float:
        return avaliar_particula(
            particula,
            distancias,
            seed=seed_avaliacao,
            num_execucoes_avaliacao=num_execucoes_avaliacao,
        )

    return executar_pso(
        _avaliar,
        num_particulas=num_particulas,
        pso_iteracoes=pso_iteracoes,
        w_inicial=w_inicial,
        w_decaimento=w_decaimento,
        c1=c1,
        c2=c2,
        chi=chi,
        descricao=f"{n_cidades} cidades",
    )


def avaliar_particula_classica(
    particula: ParticulaClassica,
    distancias: list[list[float]],
    seed: int,
    *,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> float:
    alpha, beta, rho, q = particula.parametros()
    resultados = []
    for i in range(num_execucoes_avaliacao):
        resultado = executar_aco_classico(distancias, seed + i, alpha, beta, rho, q)
        resultados.append(resultado["melhor_distancia"])
    fitness = sum(resultados) / len(resultados)
    particula.fitness = fitness
    return fitness


def otimizar_parametros_aco_com_pso_classico(
    distancias: list[list[float]],
    *,
    num_particulas: int = NUM_PARTICULAS,
    pso_iteracoes: int = PSO_CLASSICO_ITERACOES,
    w: float = W_CLASSICO,
    c1: float = C1_CLASSICO,
    c2: float = C2_CLASSICO,
    num_execucoes_avaliacao: int = PSO_EXECUCOES_AVALIACAO,
) -> dict:
    def _avaliar(particula: ParticulaClassica, seed: int) -> float:
        return avaliar_particula_classica(
            particula,
            distancias,
            seed,
            num_execucoes_avaliacao=num_execucoes_avaliacao,
        )

    return executar_pso_classico(
        _avaliar,
        num_particulas=num_particulas,
        pso_iteracoes=pso_iteracoes,
        w=w,
        c1=c1,
        c2=c2,
    )
