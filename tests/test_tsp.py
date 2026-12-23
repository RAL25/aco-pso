"""Testes unitários para o módulo TSP (Etapa 4.2)."""

import math
import unittest

from aco_pso.problems.tsp import (
    TSPInstance,
    calcular_distancia_rota,
    gerar_cidades,
    gerar_matriz_distancias,
)


class TestTSP(unittest.TestCase):
    def test_geracao_cidades_quantidade_e_limites(self) -> None:
        inst = TSPInstance.generate(num_cities=15, seed=123, perimeter=500)
        self.assertEqual(inst.num_cities, 15)
        for x, y in inst.cities:
            self.assertGreaterEqual(x, 0.0)
            self.assertLessEqual(x, 500.0)
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(y, 500.0)

    def test_matriz_distancias_simetria_e_diagonal_zero(self) -> None:
        inst = TSPInstance.generate(num_cities=12, seed=42)
        matrix = inst.distance_matrix
        self.assertEqual(len(matrix), 12)
        for i in range(12):
            self.assertEqual(matrix[i][i], 0.0)
            for j in range(12):
                self.assertAlmostEqual(matrix[i][j], matrix[j][i], places=10)
                self.assertGreaterEqual(matrix[i][j], 0.0)

    def test_distancia_entre_cidades_exata(self) -> None:
        coords = [(0.0, 0.0), (3.0, 4.0), (3.0, 0.0)]
        inst = TSPInstance.from_coordinates(coords)
        self.assertAlmostEqual(inst.distance(0, 1), 5.0, places=9)
        self.assertAlmostEqual(inst.distance(1, 2), 4.0, places=9)
        self.assertAlmostEqual(inst.distance(2, 0), 3.0, places=9)
        self.assertAlmostEqual(inst.route_length([0, 1, 2]), 12.0, places=9)

    def test_reprodutibilidade_com_mesma_semente(self) -> None:
        inst1 = TSPInstance.generate(num_cities=20, seed=2026)
        inst2 = TSPInstance.generate(num_cities=20, seed=2026)
        inst3 = TSPInstance.generate(num_cities=20, seed=9999)
        self.assertEqual(inst1.cities, inst2.cities)
        self.assertEqual(inst1.distance_matrix, inst2.distance_matrix)
        self.assertNotEqual(inst1.cities, inst3.cities)

    def test_validacao_rota_e_serializacao(self) -> None:
        inst = TSPInstance.generate(num_cities=5, seed=7)
        self.assertTrue(inst.is_valid_route([0, 1, 2, 3, 4]))
        self.assertFalse(inst.is_valid_route([0, 1, 2, 3, 3]))
        self.assertFalse(inst.is_valid_route([0, 1, 2]))

        reconstructed = TSPInstance.from_dict(inst.to_dict())
        self.assertEqual(inst.cities, reconstructed.cities)
        self.assertEqual(inst.distance_matrix, reconstructed.distance_matrix)

    def test_funcoes_utilitarias_compatibilidade(self) -> None:
        cidades = gerar_cidades(6, seed=10, perimetro=100)
        matriz = gerar_matriz_distancias(cidades, arredondar=True)
        dist = calcular_distancia_rota([0, 1, 2, 3, 4, 5], matriz)
        self.assertGreater(dist, 0.0)
        self.assertAlmostEqual(matriz[0][1], round(math.hypot(cidades[0][0] - cidades[1][0], cidades[0][1] - cidades[1][1]), 2))


if __name__ == "__main__":
    unittest.main()
