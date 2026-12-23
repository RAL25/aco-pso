"""Testes unitários para o módulo PSO corrigido (Etapa 4.4)."""

import random
import unittest

from aco_pso.algorithms.pso import (
    DEFAULT_ACO_SEARCH_SPACE,
    PSOConfig,
    Particle,
    ParticleSwarmOptimization,
    VariableSpec,
)


class TestPSO(unittest.TestCase):
    def test_inicializacao_limites_e_decodificacao(self) -> None:
        rng = random.Random(10)
        p = Particle(DEFAULT_ACO_SEARCH_SPACE, rng)
        decoded = p.decoded_position()
        for spec in DEFAULT_ACO_SEARCH_SPACE:
            self.assertGreaterEqual(p.position[spec.name], spec.low)
            self.assertLessEqual(p.position[spec.name], spec.high)
            if spec.is_discrete:
                self.assertIsInstance(decoded[spec.name], int)

    def test_atualizacao_velocidade_posicao_pbest_gbest(self) -> None:
        specs = (
            VariableSpec("x", -5.0, 5.0, is_discrete=False),
            VariableSpec("y", -5.0, 5.0, is_discrete=False),
        )
        cfg = PSOConfig(
            num_particles=10,
            max_iterations=25,
            stagnation_limit=None,
            inertia_strategy="linear_decay",
            seed=42,
        )
        pso = ParticleSwarmOptimization(specs, cfg)
        rng = random.Random(123)
        particle = Particle(specs, rng, initial_position={"x": 4.0, "y": -4.0})
        particle.fitness = 32.0
        self.assertTrue(particle.update_pbest())
        self.assertAlmostEqual(particle.best_fitness, 32.0)

        pso.update_velocity(particle, {"x": 0.0, "y": 0.0}, w=0.7, rng=rng)
        self.assertNotEqual(particle.velocity["x"], 0.0)
        self.assertNotEqual(particle.velocity["y"], 0.0)

        pso.update_position(particle)
        self.assertGreaterEqual(particle.position["x"], -5.0)
        self.assertLessEqual(particle.position["x"], 5.0)

    def test_otimizacao_esfera_e_reprodutibilidade(self) -> None:
        specs = (
            VariableSpec("x", -5.0, 5.0),
            VariableSpec("y", -5.0, 5.0),
            VariableSpec("n", 1.0, 10.0, is_discrete=True),
        )

        def sphere(params: dict[str, float | int]) -> float:
            return float(params["x"]) ** 2 + float(params["y"]) ** 2 + (int(params["n"]) - 4) ** 2

        for strategy in ("clerc", "linear_decay", "exponential_decay", "constant"):
            cfg = PSOConfig(
                num_particles=12,
                max_iterations=20,
                stagnation_limit=None,
                inertia_strategy=strategy,
                seed=99,
            )
            r1 = ParticleSwarmOptimization(specs, cfg).optimize(sphere)
            r2 = ParticleSwarmOptimization(specs, cfg).optimize(sphere)
            self.assertAlmostEqual(r1.best_fitness, r2.best_fitness, places=9)
            self.assertEqual(r1.best_decoded, r2.best_decoded)
            self.assertLess(r1.best_fitness, 1.0)
            self.assertEqual(len(r1.history_best), 20)
            self.assertEqual(len(r1.history_diversity), 20)

    def test_criterio_parada_estagnacao_e_cache_discreto(self) -> None:
        specs = (VariableSpec("k", 1.0, 3.0, is_discrete=True),)
        calls = 0

        def flat_objective(params: dict[str, float | int]) -> float:
            nonlocal calls
            calls += 1
            return float(abs(int(params["k"]) - 2))

        cfg = PSOConfig(
            num_particles=8,
            max_iterations=30,
            stagnation_limit=3,
            use_cache=True,
            seed=7,
        )
        res = ParticleSwarmOptimization(specs, cfg).optimize(flat_objective)
        self.assertEqual(res.stopped_by, "stagnation")
        self.assertLess(res.iterations, 30)
        self.assertGreater(res.cache_hits, 0)
        self.assertLessEqual(calls, 3)


if __name__ == "__main__":
    unittest.main()
