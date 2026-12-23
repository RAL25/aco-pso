"""Avaliação de custo computacional (tempo, avaliações, iterações e memória)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import statistics
import tracemalloc
from typing import Any


@dataclass
class ComputationalMetrics:
    """Métricas computacionais de uma execução individual de um algoritmo."""

    algorithm: str
    total_time_s: float
    tuning_time_s: float = 0.0
    final_aco_time_s: float = 0.0
    total_evaluations: int = 0
    tuning_evaluations: int = 0
    final_aco_evaluations: int = 0
    iterations: int = 0
    pso_iterations: int = 0
    peak_memory_kb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryTracker:
    """Context manager leve para medir pico de memória em KB via `tracemalloc`."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.peak_kb: float | None = None
        self._started_here = False

    def __enter__(self) -> MemoryTracker:
        if not self.enabled:
            return self
        try:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._started_here = True
            else:
                tracemalloc.reset_peak()
        except Exception:
            self.enabled = False
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self.enabled:
            return
        try:
            _, peak = tracemalloc.get_traced_memory()
            self.peak_kb = peak / 1024.0
            if self._started_here:
                tracemalloc.stop()
        except Exception:
            self.peak_kb = None


def summarize_computational_cost(metrics_list: Sequence[ComputationalMetrics]) -> dict[str, Any]:
    """Consolida métricas computacionais ao longo de múltiplas execuções."""
    if not metrics_list:
        return {}

    total_times = [m.total_time_s for m in metrics_list]
    tuning_times = [m.tuning_time_s for m in metrics_list]
    aco_times = [m.final_aco_time_s for m in metrics_list]
    total_evals = [m.total_evaluations for m in metrics_list]
    tuning_evals = [m.tuning_evaluations for m in metrics_list]
    aco_evals = [m.final_aco_evaluations for m in metrics_list]
    iters = [m.iterations for m in metrics_list]
    mems = [m.peak_memory_kb for m in metrics_list if m.peak_memory_kb is not None]

    return {
        "algorithm": metrics_list[0].algorithm,
        "runs": len(metrics_list),
        "total_time_sum_s": sum(total_times),
        "total_time_mean_s": statistics.mean(total_times),
        "total_time_std_s": statistics.stdev(total_times) if len(total_times) > 1 else 0.0,
        "tuning_time_mean_s": statistics.mean(tuning_times),
        "final_aco_time_mean_s": statistics.mean(aco_times),
        "total_evaluations_mean": statistics.mean(total_evals),
        "tuning_evaluations_mean": statistics.mean(tuning_evals),
        "final_aco_evaluations_mean": statistics.mean(aco_evals),
        "iterations_mean": statistics.mean(iters),
        "peak_memory_mean_kb": statistics.mean(mems) if mems else None,
        "peak_memory_max_kb": max(mems) if mems else None,
    }


def compare_computational_cost(
    aco_summary: dict[str, Any],
    hybrid_summary: dict[str, Any],
) -> dict[str, Any]:
    """Compara o custo computacional entre ACO puro e abordagem híbrida ACO-PSO."""
    aco_t = float(aco_summary.get("total_time_mean_s", 0.0))
    hyb_t = float(hybrid_summary.get("total_time_mean_s", 0.0))
    aco_e = float(aco_summary.get("total_evaluations_mean", 0.0))
    hyb_e = float(hybrid_summary.get("total_evaluations_mean", 0.0))
    tuning_t = float(hybrid_summary.get("tuning_time_mean_s", 0.0))

    return {
        "aco_time_mean_s": aco_t,
        "hybrid_time_mean_s": hyb_t,
        "hybrid_tuning_time_mean_s": tuning_t,
        "hybrid_final_aco_time_mean_s": float(hybrid_summary.get("final_aco_time_mean_s", 0.0)),
        "time_overhead_ratio": (hyb_t / aco_t) if aco_t > 0 else 0.0,
        "tuning_time_share_pct": (tuning_t / hyb_t * 100.0) if hyb_t > 0 else 0.0,
        "aco_evaluations_mean": aco_e,
        "hybrid_evaluations_mean": hyb_e,
        "evaluations_overhead_ratio": (hyb_e / aco_e) if aco_e > 0 else 0.0,
    }
