"""Ponte Python pura (100% compatível com Pyodide/WebAssembly) para a interface web.

Não importa `matplotlib` nem dependências nativas indisponíveis no navegador.
Fornece execução incremental por gerador (`InteractiveExperimentSession`) para
permitir pausa, retomada, interrupção e acompanhamento em tempo real em Web Workers
sem depender de SharedArrayBuffer.
"""

from __future__ import annotations

from collections.abc import Generator
import csv
import io
import json
import random
import time
from typing import Any

from aco_pso import __version__
from aco_pso.algorithms.aco.ant import Ant
from aco_pso.algorithms.aco.pheromone import PheromoneMatrix
from aco_pso.algorithms.aco.solver import ACOConfig, ACOResult, AntColonyOptimization
from aco_pso.algorithms.hybrid.aco_pso import HybridACOPSO, HybridConfig
from aco_pso.algorithms.hybrid.cooperative import CooperativeHybridACOPSO, CooperativeHybridConfig
from aco_pso.algorithms.hybrid.dynamic import DynamicHybridACOPSO, DynamicHybridConfig
from aco_pso.algorithms.pso.particle import DEFAULT_ACO_SEARCH_SPACE, Particle
from aco_pso.algorithms.pso.pso import PSOConfig, ParticleSwarmOptimization, compute_swarm_diversity
from aco_pso.evaluation.computational import (
    ComputationalMetrics,
    compare_computational_cost,
    summarize_computational_cost,
)
from aco_pso.evaluation.statistics import (
    descriptive_statistics,
    friedman_test,
    wilcoxon_signed_rank,
)
from aco_pso.experiments.config import ExperimentConfig
from aco_pso.experiments.storage import collect_environment_metadata, generate_experiment_id
from aco_pso.problems.tsp import TSPInstance


def get_project_version() -> str:
    return __version__


def get_default_config_json() -> str:
    return ExperimentConfig(save_results=False, generate_plots=False).to_json()


def generate_preview_tsp_json(num_cities: int, seed: int, perimeter: int = 1000) -> str:
    inst = TSPInstance.generate(num_cities=int(num_cities), seed=int(seed), perimeter=int(perimeter))
    return json.dumps(inst.to_dict(), ensure_ascii=False)


def _iter_aco(
    instance: TSPInstance,
    cfg: ACOConfig,
    *,
    seed: int,
    initial_pheromones: PheromoneMatrix | None = None,
    algorithm_label: str = "aco",
    run_index: int = 1,
    total_runs: int = 1,
) -> Generator[dict[str, Any], None, ACOResult]:
    """Gerador incremental do ACO que produz eventos de progresso por iteração."""
    rng = random.Random(seed)
    pheromones = (
        initial_pheromones.copy()
        if initial_pheromones is not None
        else PheromoneMatrix(instance.num_cities, cfg.initial_pheromone)
    )
    best_route: list[int] = []
    best_distance = float("inf")
    history_best: list[float] = []
    history_mean: list[float] = []
    stagnation = 0
    iteration = 0
    evaluations = 0
    stopped_by = "max_iterations"
    t0 = time.perf_counter()

    while iteration < cfg.max_iterations:
        if cfg.stagnation_limit is not None and stagnation >= cfg.stagnation_limit:
            stopped_by = "stagnation"
            break

        sols: list[tuple[list[int], float]] = []
        iter_best_route: list[int] = []
        iter_best_dist = float("inf")
        dist_sum = 0.0

        for _ in range(cfg.num_ants):
            ant = Ant(rng.randint(0, instance.num_cities - 1))
            route = ant.construct_route(instance, pheromones, cfg.alpha, cfg.beta, rng)
            d = ant.distance
            evaluations += 1
            dist_sum += d
            sols.append((route, d))
            if d < iter_best_dist:
                iter_best_dist = d
                iter_best_route = route

        if iter_best_dist < best_distance:
            best_distance = iter_best_dist
            best_route = iter_best_route[:]
            stagnation = 0
        else:
            stagnation += 1

        mean_dist = dist_sum / len(sols)
        history_best.append(best_distance)
        history_mean.append(mean_dist)

        pheromones.evaporate(cfg.rho)
        pheromones.deposit_all(sols, cfg.q)
        if cfg.elitist_weight > 0.0 and best_route:
            pheromones.reinforce_elite(best_route, best_distance, cfg.q, weight=cfg.elitist_weight)

        iteration += 1
        yield {
            "type": "progress",
            "phase": "aco",
            "algorithm": algorithm_label,
            "run_index": run_index,
            "total_runs": total_runs,
            "iteration": iteration,
            "max_iterations": cfg.max_iterations,
            "current_distance": iter_best_dist,
            "mean_distance": mean_dist,
            "best_distance": best_distance,
            "best_route": best_route,
            "elapsed_time": time.perf_counter() - t0,
        }

    return ACOResult(
        best_route=best_route,
        best_distance=best_distance,
        history_best=history_best,
        history_mean=history_mean,
        iterations=iteration,
        evaluations=evaluations,
        elapsed_time=time.perf_counter() - t0,
        stopped_by=stopped_by,
        parameters=cfg.to_dict(),
    )


def _iter_pso_tuning(
    instance: TSPInstance,
    exp_cfg: ExperimentConfig,
    *,
    pso_seed: int,
    train_seeds: list[int],
    algorithm_label: str,
    run_index: int,
    collect_elite: bool = False,
) -> Generator[dict[str, Any], None, dict[str, Any]]:
    """Gerador incremental do PSO que produz eventos de progresso a cada geração."""
    pso_cfg = exp_cfg.pso
    pso_helper = ParticleSwarmOptimization(DEFAULT_ACO_SEARCH_SPACE, pso_cfg)
    rng = random.Random(pso_seed)
    swarm: list[Particle] = pso_helper._initialize_swarm(rng)

    gbest_pos: dict[str, float] = dict(swarm[0].position)
    gbest_decoded: dict[str, float | int] = swarm[0].decoded_position()
    gbest_fitness = float("inf")

    hist_best: list[float] = []
    hist_mean: list[float] = []
    hist_div: list[float] = []
    eval_cache: dict[tuple[tuple[str, float | int], ...], float] = {}
    elite_archive: list[tuple[float, list[int]]] = []
    seen_routes: set[tuple[int, ...]] = set()

    tuning_route_evals = 0
    pso_evals = 0
    cache_hits = 0
    stagnation = 0
    iteration = 0
    t0 = time.perf_counter()

    while iteration < pso_cfg.max_iterations:
        if pso_cfg.stagnation_limit is not None and stagnation >= pso_cfg.stagnation_limit:
            break

        improved = False
        iter_fits: list[float] = []
        for p in swarm:
            key = p.cache_key()
            if pso_cfg.use_cache and key in eval_cache:
                fit = eval_cache[key]
                cache_hits += 1
            else:
                dec = p.decoded_position()
                aco_eval_cfg = ACOConfig(
                    alpha=float(dec["alpha"]),
                    beta=float(dec["beta"]),
                    rho=float(dec["rho"]),
                    q=float(dec["q"]),
                    num_ants=int(round(dec["num_ants"])),
                    initial_pheromone=exp_cfg.aco.initial_pheromone,
                    max_iterations=exp_cfg.hybrid_eval_max_iterations,
                    stagnation_limit=exp_cfg.hybrid_eval_stagnation_limit,
                )
                solver = AntColonyOptimization(aco_eval_cfg)
                dists: list[float] = []
                for s in train_seeds:
                    r = solver.solve(instance, seed=s)
                    dists.append(r.best_distance)
                    tuning_route_evals += r.evaluations
                    if collect_elite and r.best_route:
                        rkey = tuple(r.best_route)
                        if rkey not in seen_routes:
                            seen_routes.add(rkey)
                            elite_archive.append((r.best_distance, r.best_route[:]))
                            elite_archive.sort(key=lambda x: x[0])
                            if len(elite_archive) > exp_cfg.cooperative_elite_size:
                                del elite_archive[exp_cfg.cooperative_elite_size :]
                fit = sum(dists) / len(dists)
                pso_evals += 1
                if pso_cfg.use_cache:
                    eval_cache[key] = fit

            p.fitness = fit
            iter_fits.append(fit)
            p.update_pbest()
            if fit + pso_cfg.tolerance < gbest_fitness:
                gbest_fitness = fit
                gbest_pos = dict(p.position)
                gbest_decoded = p.decoded_position()
                improved = True
            elif fit < gbest_fitness:
                gbest_fitness = fit
                gbest_pos = dict(p.position)
                gbest_decoded = p.decoded_position()

        stagnation = 0 if improved else stagnation + 1
        div = compute_swarm_diversity(swarm)
        mean_fit = sum(iter_fits) / len(iter_fits)
        hist_best.append(gbest_fitness)
        hist_mean.append(mean_fit)
        hist_div.append(div)

        w = pso_helper._inertia_weight(iteration)
        for p in swarm:
            pso_helper.update_velocity(p, gbest_pos, w, rng)
            pso_helper.update_position(p)

        iteration += 1
        yield {
            "type": "progress",
            "phase": "pso",
            "algorithm": algorithm_label,
            "run_index": run_index,
            "total_runs": exp_cfg.num_runs,
            "iteration": iteration,
            "max_iterations": pso_cfg.max_iterations,
            "best_fitness": gbest_fitness,
            "mean_fitness": mean_fit,
            "diversity": div,
            "best_params": dict(gbest_decoded),
            "best_route": elite_archive[0][1] if elite_archive else [],
            "elapsed_time": time.perf_counter() - t0,
        }

    return {
        "best_decoded": gbest_decoded,
        "best_fitness": gbest_fitness,
        "history_best": hist_best,
        "history_diversity": hist_div,
        "iterations": iteration,
        "tuning_route_evals": tuning_route_evals,
        "cache_hits": cache_hits,
        "elapsed_time": time.perf_counter() - t0,
        "elite_archive": elite_archive,
    }


class InteractiveExperimentSession:
    """Sessão incremental que permite pausar, retomar e interromper no Web Worker."""

    def __init__(self, config_json: str) -> None:
        self.config = ExperimentConfig.from_json(config_json)
        self.config.save_results = False
        self.config.generate_plots = False
        self.config.track_memory = False
        self.config.validate()
        self._gen = self._run_generator()
        self.finished = False
        self.result: dict[str, Any] | None = None

    def step_json(self) -> str:
        """Avança exatamente 1 passo (1 iteração ACO ou 1 geração PSO) e retorna JSON."""
        if self.finished:
            return json.dumps({"type": "done", "result": self.result}, ensure_ascii=False)
        try:
            event = next(self._gen)
            return json.dumps(event, ensure_ascii=False)
        except StopIteration as stop:
            self.finished = True
            self.result = stop.value
            return json.dumps({"type": "done", "result": self.result}, ensure_ascii=False)

    def _run_generator(self) -> Generator[dict[str, Any], None, dict[str, Any]]:
        exp_id = generate_experiment_id(self.config.experiment_name)
        instance = TSPInstance.generate(
            num_cities=self.config.tsp.num_cities,
            seed=self.config.tsp.seed,
            perimeter=self.config.tsp.perimeter,
            name=self.config.tsp.name,
        )

        yield {
            "type": "started",
            "experiment_id": exp_id,
            "tsp_instance": instance.to_dict(),
        }

        mode = self.config.algorithm
        if mode == "comparative":
            strategies = ["aco", "aco_pso"]
        elif mode == "all_strategies":
            strategies = ["aco", "aco_pso", "dynamic_hybrid", "cooperative_hybrid"]
        else:
            strategies = [mode]

        algorithms_results: dict[str, Any] = {}
        t_start = time.perf_counter()

        for strategy in strategies:
            runs_data: list[dict[str, Any]] = []
            comp_list: list[ComputationalMetrics] = []

            for run_idx in range(self.config.num_runs):
                run_seed = self.config.base_seed + run_idx

                if strategy == "aco":
                    aco_res = yield from _iter_aco(
                        instance,
                        self.config.aco,
                        seed=run_seed,
                        algorithm_label="aco",
                        run_index=run_idx + 1,
                        total_runs=self.config.num_runs,
                    )
                    comp = ComputationalMetrics(
                        algorithm="aco",
                        total_time_s=aco_res.elapsed_time,
                        tuning_time_s=0.0,
                        final_aco_time_s=aco_res.elapsed_time,
                        total_evaluations=aco_res.evaluations,
                        tuning_evaluations=0,
                        final_aco_evaluations=aco_res.evaluations,
                        iterations=aco_res.iterations,
                        pso_iterations=0,
                    )
                    runs_data.append(
                        {
                            "run_index": run_idx + 1,
                            "seed": run_seed,
                            "best_distance": aco_res.best_distance,
                            "best_route": aco_res.best_route,
                            "history_best": aco_res.history_best,
                            "history_mean": aco_res.history_mean,
                            "pso_history_best": [],
                            "pso_history_diversity": [],
                            "stopped_by": aco_res.stopped_by,
                            "parameters": aco_res.parameters,
                            "computational": comp.to_dict(),
                        }
                    )
                    comp_list.append(comp)

                elif strategy in ("aco_pso", "cooperative_hybrid"):
                    pso_seed = self.config.base_seed + 5000 + run_idx * 37
                    train_base = self.config.base_seed + 10000 + run_idx * 100
                    train_seeds = [train_base + i for i in range(self.config.hybrid_eval_runs)]
                    is_coop = strategy == "cooperative_hybrid"

                    pso_info = yield from _iter_pso_tuning(
                        instance,
                        self.config,
                        pso_seed=pso_seed,
                        train_seeds=train_seeds,
                        algorithm_label=strategy,
                        run_index=run_idx + 1,
                        collect_elite=is_coop,
                    )

                    best_p = pso_info["best_decoded"]
                    best_aco_cfg = ACOConfig(
                        alpha=float(best_p["alpha"]),
                        beta=float(best_p["beta"]),
                        rho=float(best_p["rho"]),
                        q=float(best_p["q"]),
                        num_ants=int(round(best_p["num_ants"])),
                        initial_pheromone=self.config.aco.initial_pheromone,
                        max_iterations=self.config.aco.max_iterations,
                        stagnation_limit=self.config.aco.stagnation_limit,
                        elitist_weight=self.config.cooperative_elitist_weight if is_coop else 0.0,
                    )

                    warm_pm = None
                    elite_archive = pso_info["elite_archive"]
                    if is_coop and elite_archive:
                        warm_pm = PheromoneMatrix(instance.num_cities, self.config.aco.initial_pheromone)
                        for rank, (edist, eroute) in enumerate(elite_archive, start=1):
                            warm_pm.reinforce_elite(
                                eroute,
                                edist,
                                best_aco_cfg.q,
                                weight=self.config.cooperative_warm_start_strength / rank,
                            )

                    final_aco = yield from _iter_aco(
                        instance,
                        best_aco_cfg,
                        seed=run_seed,
                        initial_pheromones=warm_pm,
                        algorithm_label=strategy,
                        run_index=run_idx + 1,
                        total_runs=self.config.num_runs,
                    )

                    if is_coop and elite_archive and elite_archive[0][0] < final_aco.best_distance:
                        final_aco.best_distance = elite_archive[0][0]
                        final_aco.best_route = elite_archive[0][1][:]

                    total_t = pso_info["elapsed_time"] + final_aco.elapsed_time
                    total_e = pso_info["tuning_route_evals"] + final_aco.evaluations
                    comp = ComputationalMetrics(
                        algorithm=strategy,
                        total_time_s=total_t,
                        tuning_time_s=pso_info["elapsed_time"],
                        final_aco_time_s=final_aco.elapsed_time,
                        total_evaluations=total_e,
                        tuning_evaluations=pso_info["tuning_route_evals"],
                        final_aco_evaluations=final_aco.evaluations,
                        iterations=final_aco.iterations,
                        pso_iterations=pso_info["iterations"],
                    )
                    runs_data.append(
                        {
                            "run_index": run_idx + 1,
                            "seed": run_seed,
                            "pso_seed": pso_seed,
                            "best_distance": final_aco.best_distance,
                            "best_route": final_aco.best_route,
                            "history_best": final_aco.history_best,
                            "history_mean": final_aco.history_mean,
                            "pso_history_best": pso_info["history_best"],
                            "pso_history_diversity": pso_info["history_diversity"],
                            "pso_cache_hits": pso_info["cache_hits"],
                            "stopped_by": final_aco.stopped_by,
                            "parameters": best_aco_cfg.to_dict(),
                            "computational": comp.to_dict(),
                        }
                    )
                    comp_list.append(comp)

                elif strategy == "dynamic_hybrid":
                    # Executa dinâmico coletando eventos de progresso em buffer curto por execução
                    events_buf: list[dict[str, Any]] = []
                    dcfg = DynamicHybridConfig(
                        num_ants=self.config.aco.num_ants,
                        initial_pheromone=self.config.aco.initial_pheromone,
                        max_iterations=self.config.aco.max_iterations,
                        stagnation_limit=self.config.aco.stagnation_limit,
                        adaptation_interval=self.config.dynamic_adaptation_interval,
                        swarm_size=self.config.dynamic_swarm_size,
                        seed=run_seed,
                    )
                    res = DynamicHybridACOPSO(dcfg).solve(
                        instance,
                        seed=run_seed,
                        on_progress=lambda ev: events_buf.append(ev),
                    )
                    if events_buf:
                        last_ev = events_buf[-1]
                        yield {
                            "type": "progress",
                            **last_ev,
                            "algorithm": "dynamic_hybrid",
                            "run_index": run_idx + 1,
                            "total_runs": self.config.num_runs,
                        }
                    comp = ComputationalMetrics(
                        algorithm="dynamic_hybrid",
                        total_time_s=res.total_elapsed_time,
                        tuning_time_s=0.0,
                        final_aco_time_s=res.final_aco_result.elapsed_time,
                        total_evaluations=res.total_evaluations,
                        tuning_evaluations=0,
                        final_aco_evaluations=res.final_aco_result.evaluations,
                        iterations=res.final_aco_result.iterations,
                        pso_iterations=res.pso_result.iterations,
                    )
                    runs_data.append(
                        {
                            "run_index": run_idx + 1,
                            "seed": run_seed,
                            "best_distance": res.best_distance,
                            "best_route": res.best_route,
                            "history_best": res.final_aco_result.history_best,
                            "history_mean": res.final_aco_result.history_mean,
                            "pso_history_best": res.pso_result.history_best,
                            "pso_history_diversity": res.pso_result.history_diversity,
                            "stopped_by": res.final_aco_result.stopped_by,
                            "parameters": res.best_aco_config.to_dict(),
                            "computational": comp.to_dict(),
                        }
                    )
                    comp_list.append(comp)

            distances = [r["best_distance"] for r in runs_data]
            best_idx = distances.index(min(distances))
            algorithms_results[strategy] = {
                "runs": runs_data,
                "distances": distances,
                "best_distance": runs_data[best_idx]["best_distance"],
                "best_route": runs_data[best_idx]["best_route"],
                "best_parameters": runs_data[best_idx]["parameters"],
                "statistics": descriptive_statistics(distances),
                "computational_summary": summarize_computational_cost(comp_list),
            }

        statistical_tests: dict[str, Any] = {}
        cost_comparisons: dict[str, Any] = {}
        algo_names = list(algorithms_results.keys())
        if "aco" in algorithms_results:
            aco_dists = algorithms_results["aco"]["distances"]
            aco_comp = algorithms_results["aco"]["computational_summary"]
            for other in algo_names:
                if other == "aco":
                    continue
                other_dists = algorithms_results[other]["distances"]
                if len(aco_dists) == len(other_dists):
                    statistical_tests[f"wilcoxon_aco_vs_{other}"] = wilcoxon_signed_rank(
                        aco_dists, other_dists, name_a="aco", name_b=other
                    )
                cost_comparisons[f"aco_vs_{other}"] = compare_computational_cost(
                    aco_comp, algorithms_results[other]["computational_summary"]
                )
        if len(algo_names) >= 3:
            min_len = min(len(algorithms_results[a]["distances"]) for a in algo_names)
            if min_len >= 2:
                groups = {a: algorithms_results[a]["distances"][:min_len] for a in algo_names}
                statistical_tests["friedman_all"] = friedman_test(groups)

        return {
            "experiment_id": exp_id,
            "experiment_name": self.config.experiment_name,
            "algorithm_mode": self.config.algorithm,
            "total_wall_time_s": time.perf_counter() - t_start,
            "config": self.config.to_dict(),
            "environment": collect_environment_metadata(),
            "tsp_instance": instance.to_dict(),
            "algorithms": algorithms_results,
            "statistical_tests": statistical_tests,
            "cost_comparisons": cost_comparisons,
        }


def export_runs_csv(result_json: str) -> str:
    """Converte o JSON de resultado de um experimento para CSV de execuções individuais."""
    data = json.loads(result_json)
    buf = io.StringIO()
    fieldnames = [
        "experiment_id", "algorithm", "run_index", "seed", "best_distance",
        "iterations", "evaluations", "total_time_s", "tuning_time_s",
        "final_aco_time_s", "alpha", "beta", "rho", "q", "num_ants", "stopped_by",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    exp_id = data.get("experiment_id", "")
    for algo, algo_data in data.get("algorithms", {}).items():
        for run in algo_data.get("runs", []):
            p = run.get("parameters", {})
            c = run.get("computational", {})
            writer.writerow(
                {
                    "experiment_id": exp_id,
                    "algorithm": algo,
                    "run_index": run.get("run_index"),
                    "seed": run.get("seed"),
                    "best_distance": run.get("best_distance"),
                    "iterations": c.get("iterations"),
                    "evaluations": c.get("total_evaluations"),
                    "total_time_s": c.get("total_time_s"),
                    "tuning_time_s": c.get("tuning_time_s"),
                    "final_aco_time_s": c.get("final_aco_time_s"),
                    "alpha": p.get("alpha"),
                    "beta": p.get("beta"),
                    "rho": p.get("rho"),
                    "q": p.get("q"),
                    "num_ants": p.get("num_ants"),
                    "stopped_by": run.get("stopped_by"),
                }
            )
    return buf.getvalue()
