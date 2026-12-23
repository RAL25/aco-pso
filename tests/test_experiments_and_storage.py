"""Testes para gerenciamento de experimentos, reprodutibilidade e armazenamento CSV/JSON."""

import csv
from pathlib import Path
import tempfile
import unittest

from aco_pso.algorithms.aco import ACOConfig
from aco_pso.algorithms.pso import PSOConfig
from aco_pso.experiments import (
    ExperimentConfig,
    ExperimentRunner,
    ResultStorage,
    TSPConfig,
)


class TestExperimentsAndStorage(unittest.TestCase):
    def test_config_serializacao_json_roundtrip(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="teste_cfg",
            algorithm="comparative",
            num_runs=2,
            tsp=TSPConfig(num_cities=8, seed=123),
            aco=ACOConfig(alpha=1.2, beta=2.5, rho=0.35, q=15.0, num_ants=6, max_iterations=20, stagnation_limit=5),
            pso=PSOConfig(num_particles=4, max_iterations=3, stagnation_limit=2, seed=11),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exp_config.json"
            cfg.save(path)
            loaded = ExperimentConfig.load(path)
            self.assertEqual(cfg.to_dict(), loaded.to_dict())

    def test_runner_comparativo_armazenamento_e_reproducao(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(
                experiment_name="comp_8c",
                algorithm="comparative",
                num_runs=2,
                base_seed=500,
                tsp=TSPConfig(num_cities=8, seed=808),
                aco=ACOConfig(num_ants=6, max_iterations=20, stagnation_limit=8),
                pso=PSOConfig(num_particles=4, max_iterations=2, stagnation_limit=None, seed=99),
                hybrid_eval_runs=1,
                hybrid_eval_max_iterations=10,
                hybrid_eval_stagnation_limit=4,
                generate_plots=True,
                save_results=True,
                output_root=tmp,
            )
            res1 = ExperimentRunner(cfg).run()
            self.assertIn("aco", res1["algorithms"])
            self.assertIn("aco_pso", res1["algorithms"])
            self.assertIn("wilcoxon_aco_vs_aco_pso", res1["statistical_tests"])
            self.assertIn("aco_vs_aco_pso", res1["cost_comparisons"])

            saved = res1["saved_paths"]
            self.assertTrue(Path(saved["runs_csv"]).exists())
            self.assertTrue(Path(saved["summary_csv"]).exists())
            self.assertTrue(Path(saved["results_json"]).exists())
            self.assertTrue(Path(saved["config_json"]).exists())
            self.assertTrue(Path(saved["report_md"]).exists())

            # Valida leitura CSV
            with Path(saved["runs_csv"]).open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 4)  # 2 runs ACO + 2 runs ACO-PSO

            # Valida índice e recarregamento
            storage = ResultStorage(tmp)
            listed = storage.list_experiments(algorithm="aco_pso", num_cities=8)
            self.assertEqual(len(listed), 1)
            reloaded = storage.load_experiment(res1["experiment_id"])
            self.assertEqual(reloaded["experiment_id"], res1["experiment_id"])

            # Reproduz o experimento a partir da configuração salva
            cfg_loaded = storage.load_config(res1["experiment_id"])
            cfg_loaded.generate_plots = False
            res2 = ExperimentRunner(cfg_loaded).run()
            self.assertNotEqual(res1["experiment_id"], res2["experiment_id"])
            self.assertEqual(
                res1["algorithms"]["aco"]["distances"],
                res2["algorithms"]["aco"]["distances"],
            )
            self.assertEqual(
                res1["algorithms"]["aco_pso"]["distances"],
                res2["algorithms"]["aco_pso"]["distances"],
            )


if __name__ == "__main__":
    unittest.main()
