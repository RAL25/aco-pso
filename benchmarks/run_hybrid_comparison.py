"""Benchmark comparativo reprodutível das estratégias híbridas (Etapa 11).

Gera instâncias de referência em `benchmarks/instances/` e compara de forma
equivalente:
1. ACO Puro (parâmetros fixos)
2. ACO-PSO Padrão (ajuste offline de hiperparâmetros)
3. ACO-PSO Dinâmico (adaptação online via enxame PSO)
4. ACO-PSO Cooperativo (ajuste PSO + arquivo elite + warm-start de feromônio)
"""

from __future__ import annotations

import json
from pathlib import Path

from aco_pso.algorithms.aco import ACOConfig
from aco_pso.algorithms.pso import PSOConfig
from aco_pso.experiments import ExperimentConfig, ExperimentRunner, TSPConfig
from aco_pso.problems.tsp import TSPInstance


BENCHMARK_SPECS = [
    ("tsp_10_ref", 10, 1010),
    ("tsp_20_ref", 20, 2020),
    ("tsp_30_ref", 30, 3030),
]


def main() -> None:
    bench_dir = Path("benchmarks")
    instances_dir = bench_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)

    summary_report: dict[str, dict] = {}

    for name, num_cities, seed in BENCHMARK_SPECS:
        inst = TSPInstance.generate(num_cities=num_cities, seed=seed, name=name)
        (instances_dir / f"{name}.json").write_text(
            json.dumps(inst.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        cfg = ExperimentConfig(
            experiment_name=f"benchmark_{name}",
            algorithm="all_strategies",
            num_runs=5,
            base_seed=1000,
            tsp=TSPConfig(num_cities=num_cities, seed=seed, name=name),
            aco=ACOConfig(
                alpha=1.0,
                beta=2.0,
                rho=0.3,
                q=10.0,
                num_ants=12,
                max_iterations=80,
                stagnation_limit=20,
            ),
            pso=PSOConfig(
                num_particles=6,
                max_iterations=4,
                stagnation_limit=3,
                inertia_strategy="linear_decay",
                seed=42,
            ),
            hybrid_eval_runs=1,
            hybrid_eval_max_iterations=25,
            hybrid_eval_stagnation_limit=10,
            dynamic_adaptation_interval=8,
            dynamic_swarm_size=6,
            cooperative_elite_size=5,
            cooperative_warm_start_strength=0.5,
            cooperative_elitist_weight=1.0,
            save_results=False,
            generate_plots=False,
            track_memory=False,
        )

        print(f"\n=== Executando benchmark: {name} ({num_cities} cidades, 5 execuções) ===")
        data = ExperimentRunner(cfg).run(instance=inst)

        entry: dict[str, dict] = {"algorithms": {}, "statistical_tests": {}}
        for algo, res in data["algorithms"].items():
            s = res["statistics"]
            c = res["computational_summary"]
            entry["algorithms"][algo] = {
                "mean": round(s["mean"], 2),
                "median": round(s["median"], 2),
                "std": round(s["std"], 2),
                "min": round(s["min"], 2),
                "max": round(s["max"], 2),
                "ci95_low": round(s["ci95_low"], 2),
                "ci95_high": round(s["ci95_high"], 2),
                "total_time_mean_s": round(c["total_time_mean_s"], 4),
                "tuning_time_mean_s": round(c["tuning_time_mean_s"], 4),
                "final_aco_time_mean_s": round(c["final_aco_time_mean_s"], 4),
                "total_evaluations_mean": round(c["total_evaluations_mean"], 1),
                "best_parameters": res["best_parameters"],
            }
            print(
                f"  {algo:<20} | Média: {s['mean']:8.2f} (±{s['std']:6.2f}) | "
                f"Melhor: {s['min']:8.2f} | Tempo: {c['total_time_mean_s']:.3f}s | "
                f"Avaliações: {c['total_evaluations_mean']:.0f}"
            )

        for tname, tres in data["statistical_tests"].items():
            entry["statistical_tests"][tname] = {
                "p_value": round(float(tres["p_value"]), 5),
                "significant": bool(tres["significant"]),
                "interpretation": tres["interpretation"],
            }
            print(f"  [{tname}] {tres['interpretation']}")

        summary_report[name] = entry

    out_json = bench_dir / "reference_results.json"
    out_json.write_text(
        json.dumps(summary_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nBenchmark salvo em '{out_json}'.")


if __name__ == "__main__":
    main()
