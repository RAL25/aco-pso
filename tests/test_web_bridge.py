"""Testes para a ponte Pyodide/WebAssembly (`aco_pso.web_bridge`)."""

import json
import sys
import unittest

from aco_pso.web_bridge import (
    InteractiveExperimentSession,
    export_runs_csv,
    generate_preview_tsp_json,
    get_default_config_json,
)


class TestWebBridge(unittest.TestCase):
    def test_preview_e_default_config(self) -> None:
        cfg = json.loads(get_default_config_json())
        self.assertIn("tsp", cfg)
        self.assertIn("aco", cfg)
        self.assertIn("pso", cfg)

        tsp = json.loads(generate_preview_tsp_json(10, 42, 1000))
        self.assertEqual(tsp["num_cities"], 10)
        self.assertEqual(len(tsp["cities"]), 10)

    def test_sessao_incremental_e_exportacao_csv(self) -> None:
        cfg = json.loads(get_default_config_json())
        cfg["algorithm"] = "comparative"
        cfg["num_runs"] = 2
        cfg["tsp"] = {"num_cities": 7, "seed": 77, "perimeter": 1000}
        cfg["aco"]["num_ants"] = 5
        cfg["aco"]["max_iterations"] = 12
        cfg["aco"]["stagnation_limit"] = 5
        cfg["pso"]["num_particles"] = 3
        cfg["pso"]["max_iterations"] = 2
        cfg["hybrid_eval_runs"] = 1
        cfg["hybrid_eval_max_iterations"] = 8
        cfg["hybrid_eval_stagnation_limit"] = 4

        session = InteractiveExperimentSession(json.dumps(cfg))
        events = []
        final_result = None
        for _ in range(500):
            ev = json.loads(session.step_json())
            events.append(ev["type"])
            if ev["type"] == "done":
                final_result = ev["result"]
                break

        self.assertIsNotNone(final_result)
        self.assertIn("started", events)
        self.assertIn("progress", events)
        self.assertIn("done", events)
        self.assertIn("aco", final_result["algorithms"])
        self.assertIn("aco_pso", final_result["algorithms"])
        self.assertIn("wilcoxon_aco_vs_aco_pso", final_result["statistical_tests"])

        csv_text = export_runs_csv(json.dumps(final_result))
        lines = [ln for ln in csv_text.strip().splitlines() if ln]
        self.assertEqual(len(lines), 5)  # header + 2 ACO + 2 ACO-PSO


if __name__ == "__main__":
    unittest.main()
