"""Testes para as novas estratégias híbridas (Etapa 11) e modo all_strategies."""

import unittest

from aco_pso.algorithms.aco import ACOConfig
from aco_pso.algorithms.hybrid import (
    CooperativeHybridACOPSO,
    CooperativeHybridConfig,
    DynamicHybridACOPSO,
    DynamicHybridConfig,
)
from aco_pso.algorithms.pso import PSOConfig
from aco_pso.experiments import ExperimentConfig, ExperimentRunner, TSPConfig
from aco_pso.problems.tsp import TSPInstance


class TestHybridStrategies(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = TSPInstance.generate(num_cities=8, seed=42)

    def test_dynamic_hybrid_reprodutivel_e_rota_valida(self) -> None:
        cfg = DynamicHybridConfig(
            num_ants=6,
            max_iterations=30,
            stagnation_limit=None,
            adaptation_interval=5,
            swarm_size=4,
            seed=77,
        )
        r1 = DynamicHybridACOPSO(cfg).solve(self.instance)
        r2 = DynamicHybridACOPSO(cfg).solve(self.instance)

        self.assertEqual(r1.strategy, "aco_pso_dynamic")
        self.assertTrue(self.instance.is_valid_route(r1.best_route))
        self.assertAlmostEqual(r1.best_distance, r2.best_distance, places=9)
        self.assertGreater(len(r1.pso_result.config["parameter_trajectory"]), 0)

    def test_cooperative_hybrid_reprodutivel_e_rota_valida(self) -> None:
        cfg = CooperativeHybridConfig(
            pso_config=PSOConfig(num_particles=4, max_iterations=2, stagnation_limit=None, seed=55),
            aco_eval_max_iterations=12,
            aco_eval_stagnation_limit=5,
            aco_eval_runs=1,
            aco_final_max_iterations=20,
            aco_final_stagnation_limit=8,
            elite_archive_size=3,
            warm_start_strength=0.6,
            elitist_weight=1.0,
            pso_seed=55,
        )
        r1 = CooperativeHybridACOPSO(cfg).solve(self.instance)
        r2 = CooperativeHybridACOPSO(cfg).solve(self.instance)

        self.assertEqual(r1.strategy, "aco_pso_cooperative")
        self.assertTrue(self.instance.is_valid_route(r1.best_route))
        self.assertAlmostEqual(r1.best_distance, r2.best_distance, places=9)
        self.assertGreater(r1.tuning_evaluations, 0)

    def test_experimento_all_strategies_com_friedman(self) -> None:
        exp_cfg = ExperimentConfig(
            experiment_name="all_4_strategies",
            algorithm="all_strategies",
            num_runs=2,
            tsp=TSPConfig(num_cities=8, seed=42),
            aco=ACOConfig(num_ants=6, max_iterations=20, stagnation_limit=8),
            pso=PSOConfig(num_particles=4, max_iterations=2, stagnation_limit=None, seed=12),
            hybrid_eval_runs=1,
            hybrid_eval_max_iterations=10,
            hybrid_eval_stagnation_limit=4,
            dynamic_adaptation_interval=5,
            dynamic_swarm_size=4,
            save_results=False,
            generate_plots=False,
        )
        data = ExperimentRunner(exp_cfg).run()
        self.assertEqual(
            set(data["algorithms"].keys()),
            {"aco", "aco_pso", "dynamic_hybrid", "cooperative_hybrid"},
        )
        self.assertIn("friedman_all", data["statistical_tests"])


if __name__ == "__main__":
    unittest.main()
