"""Testes unitários para o módulo ACO (Etapa 4.3)."""

import random
import unittest

from aco_pso.algorithms.aco import (
    ACOConfig,
    Ant,
    AntColonyOptimization,
    PheromoneMatrix,
)
from aco_pso.problems.tsp import TSPInstance


class TestACO(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = TSPInstance.generate(num_cities=10, seed=1010)

    def test_inicializacao_evaporacao_e_deposito_feromonios(self) -> None:
        pm = PheromoneMatrix(num_cities=4, initial_value=0.5)
        self.assertAlmostEqual(pm.get(0, 1), 0.5)

        pm.evaporate(rho=0.2)
        self.assertAlmostEqual(pm.get(0, 1), 0.4)

        route = [0, 1, 2, 3]
        pm.deposit(route, distance=20.0, q=10.0)
        # 0.4 + 10/20 = 0.9 nas arestas da rota fechada (incluindo 3 -> 0)
        self.assertAlmostEqual(pm.get(0, 1), 0.9)
        self.assertAlmostEqual(pm.get(1, 0), 0.9)
        self.assertAlmostEqual(pm.get(3, 0), 0.9)
        self.assertAlmostEqual(pm.get(0, 2), 0.4)

    def test_construcao_rota_valida_e_fechada(self) -> None:
        pm = PheromoneMatrix(num_cities=self.instance.num_cities, initial_value=0.1)
        ant = Ant(start_city=3)
        route = ant.construct_route(
            self.instance,
            pm,
            alpha=1.0,
            beta=2.0,
            rng=random.Random(42),
        )
        self.assertEqual(route[0], 3)
        self.assertTrue(self.instance.is_valid_route(route))
        expected_distance = self.instance.route_length(route)
        self.assertAlmostEqual(ant.distance, expected_distance, places=9)

    def test_probabilidades_transicao_somam_um(self) -> None:
        pm = PheromoneMatrix(num_cities=self.instance.num_cities, initial_value=0.1)
        probs = Ant.transition_probabilities(
            current_city=0,
            unvisited=[1, 2, 3, 4],
            pheromones=pm,
            distance_matrix=self.instance.distance_matrix,
            alpha=1.0,
            beta=2.0,
        )
        self.assertEqual(len(probs), 4)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(all(p > 0.0 for p in probs))

    def test_criterios_parada_e_reprodutibilidade(self) -> None:
        cfg_max = ACOConfig(
            alpha=1.0,
            beta=2.0,
            rho=0.3,
            q=10.0,
            num_ants=8,
            max_iterations=15,
            stagnation_limit=None,
            seed=77,
        )
        solver = AntColonyOptimization(cfg_max)
        r1 = solver.solve(self.instance)
        r2 = solver.solve(self.instance)

        self.assertEqual(r1.iterations, 15)
        self.assertEqual(r1.stopped_by, "max_iterations")
        self.assertEqual(r1.best_route, r2.best_route)
        self.assertAlmostEqual(r1.best_distance, r2.best_distance, places=9)
        self.assertTrue(self.instance.is_valid_route(r1.best_route))
        self.assertEqual(len(r1.history_best), 15)

        cfg_stag = ACOConfig(
            alpha=1.0,
            beta=3.0,
            rho=0.5,
            q=10.0,
            num_ants=10,
            max_iterations=300,
            stagnation_limit=5,
            seed=77,
        )
        r_stag = AntColonyOptimization(cfg_stag).solve(self.instance)
        self.assertEqual(r_stag.stopped_by, "stagnation")
        self.assertLess(r_stag.iterations, 300)

        # Cancelamento explícito via callback
        r_cancel = solver.solve(self.instance, should_stop=lambda: True)
        self.assertEqual(r_cancel.stopped_by, "cancelled")
        self.assertEqual(r_cancel.iterations, 0)


if __name__ == "__main__":
    unittest.main()
