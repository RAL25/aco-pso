"""Configuração centralizada e serializável de experimentos (Etapa 5.1 e 5.3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from aco_pso.algorithms.aco.solver import ACOConfig
from aco_pso.algorithms.pso.pso import PSOConfig
from aco_pso.utils.config import DIRETORIO_RESULTADOS, PERIMETRO

VALID_EXPERIMENT_ALGORITHMS = (
    "aco",
    "aco_pso",
    "comparative",
    "dynamic_hybrid",
    "cooperative_hybrid",
    "all_strategies",
)


@dataclass
class TSPConfig:
    """Parâmetros de geração da instância TSP."""

    num_cities: int = 20
    seed: int = 2020
    perimeter: int = PERIMETRO
    name: str | None = None

    def validate(self) -> None:
        if self.num_cities < 3:
            raise ValueError("num_cities deve ser >= 3.")
        if self.perimeter <= 0:
            raise ValueError("perimeter deve ser > 0.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TSPConfig:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class ExperimentConfig:
    """Configuração completa e reproduzível de um experimento."""

    experiment_name: str = "aco_pso_experiment"
    algorithm: str = "comparative"
    num_runs: int = 5
    base_seed: int = 1000
    tsp: TSPConfig = field(default_factory=TSPConfig)
    aco: ACOConfig = field(
        default_factory=lambda: ACOConfig(
            alpha=1.0,
            beta=2.0,
            rho=0.3,
            q=10.0,
            num_ants=20,
            max_iterations=250,
            stagnation_limit=40,
        )
    )
    pso: PSOConfig = field(
        default_factory=lambda: PSOConfig(
            num_particles=10,
            max_iterations=10,
            stagnation_limit=5,
            inertia_strategy="linear_decay",
            seed=42,
        )
    )
    hybrid_eval_runs: int = 2
    hybrid_eval_max_iterations: int = 80
    hybrid_eval_stagnation_limit: int | None = 20
    dynamic_adaptation_interval: int = 10
    dynamic_swarm_size: int = 6
    cooperative_elite_size: int = 5
    cooperative_warm_start_strength: float = 0.5
    cooperative_elitist_weight: float = 1.0
    track_memory: bool = True
    generate_plots: bool = True
    save_results: bool = True
    output_root: str = str(DIRETORIO_RESULTADOS)

    def validate(self) -> None:
        if self.algorithm not in VALID_EXPERIMENT_ALGORITHMS:
            raise ValueError(f"algorithm deve ser um de {VALID_EXPERIMENT_ALGORITHMS}.")
        if self.num_runs < 1:
            raise ValueError("num_runs deve ser >= 1.")
        self.tsp.validate()
        self.aco.validate()
        self.pso.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "algorithm": self.algorithm,
            "num_runs": self.num_runs,
            "base_seed": self.base_seed,
            "tsp": self.tsp.to_dict(),
            "aco": self.aco.to_dict(),
            "pso": self.pso.to_dict(),
            "hybrid_eval_runs": self.hybrid_eval_runs,
            "hybrid_eval_max_iterations": self.hybrid_eval_max_iterations,
            "hybrid_eval_stagnation_limit": self.hybrid_eval_stagnation_limit,
            "dynamic_adaptation_interval": self.dynamic_adaptation_interval,
            "dynamic_swarm_size": self.dynamic_swarm_size,
            "cooperative_elite_size": self.cooperative_elite_size,
            "cooperative_warm_start_strength": self.cooperative_warm_start_strength,
            "cooperative_elitist_weight": self.cooperative_elitist_weight,
            "track_memory": self.track_memory,
            "generate_plots": self.generate_plots,
            "save_results": self.save_results,
            "output_root": self.output_root,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        tsp = TSPConfig.from_dict(data.get("tsp", {}))
        aco = ACOConfig.from_dict(data.get("aco", {}))
        pso = PSOConfig.from_dict(data.get("pso", {}))
        reserved = {"tsp", "aco", "pso"}
        kwargs = {
            k: v
            for k, v in data.items()
            if k in cls.__dataclass_fields__ and k not in reserved
        }
        return cls(tsp=tsp, aco=aco, pso=pso, **kwargs)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, content: str) -> ExperimentConfig:
        return cls.from_dict(json.loads(content))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
