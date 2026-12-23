"""Testes para avaliação estatística, custo computacional e visualizações (Etapas 7 e 8)."""

from pathlib import Path
import tempfile
import unittest

from aco_pso.evaluation import (
    ComputationalMetrics,
    compare_computational_cost,
    descriptive_statistics,
    effect_sizes,
    friedman_test,
    summarize_computational_cost,
    wilcoxon_signed_rank,
)
from aco_pso.problems.tsp import TSPInstance
from aco_pso.visualization import (
    plot_aco_convergence,
    plot_boxplots,
    plot_comparative_convergence,
    plot_execution_times,
    plot_means_with_ci,
    plot_objective_evaluations,
    plot_pso_convergence,
    plot_statistical_tests,
    plot_tsp_route,
)


class TestEvaluationAndViz(unittest.TestCase):
    def test_estatisticas_descritivas_completas(self) -> None:
        stats = descriptive_statistics([10.0, 12.0, 14.0, 16.0, 18.0])
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["mean"], 14.0)
        self.assertAlmostEqual(stats["median"], 14.0)
        self.assertAlmostEqual(stats["min"], 10.0)
        self.assertAlmostEqual(stats["max"], 18.0)
        self.assertAlmostEqual(stats["q1"], 12.0)
        self.assertAlmostEqual(stats["q3"], 16.0)
        self.assertAlmostEqual(stats["iqr"], 4.0)
        self.assertGreater(stats["variance"], 0.0)
        self.assertLess(stats["ci95_low"], stats["mean"])
        self.assertGreater(stats["ci95_high"], stats["mean"])

    def test_wilcoxon_e_tamanho_efeito(self) -> None:
        a = [100.0, 105.0, 110.0, 108.0, 102.0, 107.0, 104.0, 106.0]
        b = [80.0, 82.0, 85.0, 81.0, 79.0, 84.0, 80.5, 83.0]
        res = wilcoxon_signed_rank(a, b, name_a="ACO", name_b="ACO-PSO")
        self.assertTrue(res["significant"])
        self.assertLess(res["p_value"], 0.05)
        self.assertEqual(res["better_algorithm"], "ACO-PSO")
        self.assertGreater(res["effect_size"]["cliffs_delta"], 0.9)
        self.assertGreater(res["effect_size"]["cohens_d"], 2.0)

        tie = wilcoxon_signed_rank([10.0, 20.0], [10.0, 20.0])
        self.assertFalse(tie["significant"])
        self.assertEqual(tie["p_value"], 1.0)

    def test_friedman_e_pos_teste(self) -> None:
        groups = {
            "aco": [120.0, 125.0, 118.0, 122.0, 124.0, 119.0],
            "aco_pso": [105.0, 108.0, 102.0, 104.0, 107.0, 103.0],
            "cooperative": [92.0, 95.0, 90.0, 93.0, 94.0, 91.0],
        }
        res = friedman_test(groups)
        self.assertTrue(res["significant"])
        self.assertLess(res["p_value"], 0.01)
        self.assertEqual(res["best_ranked_algorithm"], "cooperative")
        self.assertEqual(len(res["posthoc_pairwise"]), 3)

    def test_custo_computacional_e_graficos(self) -> None:
        m_aco = [
            ComputationalMetrics("aco", 0.2, 0.0, 0.2, 400, 0, 400, 20, 0, 120.0),
            ComputationalMetrics("aco", 0.25, 0.0, 0.25, 450, 0, 450, 22, 0, 130.0),
        ]
        m_hyb = [
            ComputationalMetrics("aco_pso", 1.2, 1.0, 0.2, 2400, 2000, 400, 20, 5, 180.0),
            ComputationalMetrics("aco_pso", 1.1, 0.9, 0.2, 2200, 1800, 400, 20, 5, 170.0),
        ]
        s_aco = summarize_computational_cost(m_aco)
        s_hyb = summarize_computational_cost(m_hyb)
        cmp = compare_computational_cost(s_aco, s_hyb)
        self.assertGreater(cmp["time_overhead_ratio"], 4.0)
        self.assertGreater(cmp["tuning_time_share_pct"], 70.0)

        inst = TSPInstance.generate(8, seed=10)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = [
                plot_aco_convergence([[100, 90, 85], [105, 92, 84]], output_path=out / "c_aco.png"),
                plot_pso_convergence([[95, 88, 84]], [[0.4, 0.2, 0.1]], output_path=out / "c_pso.png"),
                plot_comparative_convergence(
                    {"aco": [[100, 90]], "aco_pso": [[92, 82]]},
                    output_path=out / "c_cmp.png",
                ),
                plot_boxplots({"aco": [100, 102], "aco_pso": [85, 88]}, output_path=out / "bp.png"),
                plot_means_with_ci(
                    {
                        "aco": descriptive_statistics([100, 102, 104]),
                        "aco_pso": descriptive_statistics([85, 87, 86]),
                    },
                    output_path=out / "ci.png",
                ),
                plot_statistical_tests(
                    {"wilcoxon": {"p_value": 0.012, "alpha": 0.05}},
                    output_path=out / "stat.png",
                ),
                plot_execution_times({"aco": s_aco, "aco_pso": s_hyb}, output_path=out / "time.png"),
                plot_objective_evaluations({"aco": s_aco, "aco_pso": s_hyb}, output_path=out / "eval.png"),
                plot_tsp_route(inst, list(range(8)), output_path=out / "route.png"),
            ]
            for p in paths:
                self.assertTrue(p.exists() and p.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
