"""Módulo de avaliação estatística e computacional."""

from aco_pso.evaluation.computational import (
    ComputationalMetrics,
    MemoryTracker,
    compare_computational_cost,
    summarize_computational_cost,
)
from aco_pso.evaluation.statistics import (
    calcular_estatisticas,
    calcular_moda,
    descriptive_statistics,
    effect_sizes,
    friedman_test,
    imprimir_resumo,
    wilcoxon_signed_rank,
)

__all__ = [
    "calcular_moda",
    "calcular_estatisticas",
    "imprimir_resumo",
    "descriptive_statistics",
    "effect_sizes",
    "wilcoxon_signed_rank",
    "friedman_test",
    "ComputationalMetrics",
    "MemoryTracker",
    "summarize_computational_cost",
    "compare_computational_cost",
]
