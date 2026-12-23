"""Representação das partículas utilizadas no PSO."""

import random

from aco_pso.utils.config import (
    ALPHA_BOUNDS,
    BETA_BOUNDS,
    NA_BOUNDS,
    Q_BOUNDS,
    RHO_BOUNDS,
)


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
