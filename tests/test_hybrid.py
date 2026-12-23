"""Testes de integração da hibridização ACO-PSO (Etapa 4.5)."""

import unittest

from aco_pso.algorithms.hybrid import HybridACOPSO, HybridConfig
from aco_pso.algorithms.pso import PSOConfig
from aco_pso.problems.tsp import TSPInstance


class TestHybridACOPSO(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = TSPInstance.generate(num_cities=8, seed=1010)
        self.config = HybridConfig(
            pso_config=PSOConfig(
                num_particles=4,
                max_iterations=3,
                stagnation_limit=None,
                seed=42,
            ),
            aco_eval_max_iterations=15,
            aco_eval_stagnation_limit=5,
            aco_eval_runs=2,
            aco_final_max_iterations=30,
            aco_final_stagnation_limit=10,
            training_seed_base=1000,
            validation_seed_base=2000,
            pso_seed=42,
        )

    def test_avaliacao_particula_com_aco(self) -> None:
        hybrid = HybridACOPSO(self.config)
        mean_dist, evals = hybrid.evaluate_aco_parameters(
            self.instance,
            {"alpha": 1.0, "beta": 2.0, "rho": 0.4, "q": 10.0, "num_ants": 6},
        )
        self.assertGreater(mean_dist, 0.0)
        self.assertGreater(evals, 0)

    def test_integracao_completa_e_reprodutibilidade(self) -> None:
        hybrid = HybridACOPSO(self.config)
        r1 = hybrid.solve(self.instance)
        r2 = hybrid.solve(self.instance)

        self.assertEqual(r1.strategy, "aco_pso_standard")
        self.assertTrue(self.instance.is_valid_route(r1.best_route))
        self.assertAlmostEqual(r1.best_distance, self.instance.route_length(r1.best_route), places=9)
        self.assertAlmostEqual(r1.best_distance, r2.best_distance, places=9)
        self.assertEqual(r1.best_aco_config.to_dict(), r2.best_aco_config.to_dict())
        self.assertGreater(r1.tuning_evaluations, 0)
        self.assertEqual(r1.total_evaluations, r1.tuning_evaluations + r1.final_aco_result.evaluations)
        self.assertEqual(len(r1.pso_result.history_best), 3)


if __name__ == "__main__":
    unittest.main()
