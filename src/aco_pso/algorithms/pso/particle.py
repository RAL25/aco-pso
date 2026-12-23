"""Representação das partículas e especificações de variáveis do PSO."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from aco_pso.utils.config import (
    ALPHA_BOUNDS,
    BETA_BOUNDS,
    NA_BOUNDS,
    Q_BOUNDS,
    RHO_BOUNDS,
)
from aco_pso.utils.math_helpers import limitar


@dataclass(frozen=True)
class VariableSpec:
    """Especificação de uma dimensão do espaço de busca do PSO.

    Attributes:
        name: Nome do parâmetro (ex.: 'alpha', 'beta', 'rho', 'q', 'num_ants').
        low: Limite inferior do intervalo permitido.
        high: Limite superior do intervalo permitido.
        is_discrete: Se True, o valor decodificado é arredondado para inteiro.
        precision: Casas decimais utilizadas na chave de cache para variáveis contínuas.
    """

    name: str
    low: float
    high: float
    is_discrete: bool = False
    precision: int = 4

    @property
    def span(self) -> float:
        return self.high - self.low

    def clamp(self, value: float) -> float:
        return limitar(value, self.low, self.high)

    def decode(self, value: float) -> float | int:
        clamped = self.clamp(value)
        if self.is_discrete:
            return int(round(clamped))
        return clamped

    def cache_value(self, value: float) -> float | int:
        decoded = self.decode(value)
        if self.is_discrete:
            return int(decoded)
        return round(float(decoded), self.precision)


DEFAULT_ACO_SEARCH_SPACE: tuple[VariableSpec, ...] = (
    VariableSpec("alpha", ALPHA_BOUNDS[0], ALPHA_BOUNDS[1], is_discrete=False),
    VariableSpec("beta", BETA_BOUNDS[0], BETA_BOUNDS[1], is_discrete=False),
    VariableSpec("rho", RHO_BOUNDS[0], RHO_BOUNDS[1], is_discrete=False),
    VariableSpec("q", Q_BOUNDS[0], Q_BOUNDS[1], is_discrete=False),
    VariableSpec("num_ants", NA_BOUNDS[0], NA_BOUNDS[1], is_discrete=True),
)


class Particle:
    """Partícula genérica N-dimensional com controle de pbest, limites e decodificação."""

    def __init__(
        self,
        specs: tuple[VariableSpec, ...],
        rng: random.Random,
        *,
        initial_position: dict[str, float] | None = None,
    ) -> None:
        self.specs = specs
        if initial_position is not None:
            self.position: dict[str, float] = {
                spec.name: spec.clamp(initial_position[spec.name]) for spec in specs
            }
        else:
            self.position = {
                spec.name: rng.uniform(spec.low, spec.high) for spec in specs
            }

        self.velocity: dict[str, float] = {spec.name: 0.0 for spec in specs}
        self.best_position: dict[str, float] = dict(self.position)
        self.fitness: float = float("inf")
        self.best_fitness: float = float("inf")

    def decoded_position(self) -> dict[str, float | int]:
        """Retorna os parâmetros decodificados (contínuos e discretos) dentro dos limites."""
        return {spec.name: spec.decode(self.position[spec.name]) for spec in self.specs}

    def cache_key(self) -> tuple[tuple[str, float | int], ...]:
        """Chave determinística para evitar reavaliações redundantes após arredondamento."""
        return tuple((spec.name, spec.cache_value(self.position[spec.name])) for spec in self.specs)

    def update_pbest(self) -> bool:
        """Atualiza o melhor pessoal (pbest) caso o fitness atual melhore."""
        if self.fitness < self.best_fitness:
            self.best_fitness = self.fitness
            self.best_position = dict(self.position)
            return True
        return False

    def normalized_vector(self) -> list[float]:
        """Posição normalizada em [0, 1]^D para cálculo de diversidade do enxame."""
        return [
            (self.position[spec.name] - spec.low) / spec.span if spec.span > 0 else 0.0
            for spec in self.specs
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": dict(self.position),
            "decoded": self.decoded_position(),
            "velocity": dict(self.velocity),
            "fitness": self.fitness,
            "best_fitness": self.best_fitness,
        }


# ============================================================
# Classes legadas preservadas para compatibilidade (Etapa 1)
# ============================================================
class Particula:
    """Partícula 5D (alpha, beta, rho, q, na) — origem: legacy/program-modificado2.py."""

    def __init__(self) -> None:
        self.alpha = random.uniform(*ALPHA_BOUNDS)
        self.beta = random.uniform(*BETA_BOUNDS)
        self.rho = random.uniform(*RHO_BOUNDS)
        self.q = random.uniform(*Q_BOUNDS)
        self.na = random.uniform(*NA_BOUNDS)

        self.v_alpha = 0.0
        self.v_beta = 0.0
        self.v_rho = 0.0
        self.v_q = 0.0
        self.v_na = 0.0

        self.best_alpha = self.alpha
        self.best_beta = self.beta
        self.best_rho = self.rho
        self.best_q = self.q
        self.best_na = self.na

        self.fitness = float("inf")
        self.best_fitness = float("inf")

    def parametros(self) -> tuple[float, float, float, float, float]:
        return (self.alpha, self.beta, self.rho, self.q, self.na)


class ParticulaClassica:
    """Partícula 4D (alpha, beta, rho, q) — origem: legacy/program.py e program-modificado1.py."""

    def __init__(self) -> None:
        self.alpha = random.uniform(*ALPHA_BOUNDS)
        self.beta = random.uniform(*BETA_BOUNDS)
        self.rho = random.uniform(*RHO_BOUNDS)
        self.q = random.uniform(*Q_BOUNDS)

        self.v_alpha = 0.0
        self.v_beta = 0.0
        self.v_rho = 0.0
        self.v_q = 0.0

        self.best_alpha = self.alpha
        self.best_beta = self.beta
        self.best_rho = self.rho
        self.best_q = self.q

        self.fitness = float("inf")
        self.best_fitness = float("inf")

    def parametros(self) -> tuple[float, float, float, float]:
        return (self.alpha, self.beta, self.rho, self.q)
