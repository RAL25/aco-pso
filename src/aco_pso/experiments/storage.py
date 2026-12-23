"""Armazenamento estruturado, exportação CSV/JSON e indexação de resultados (Etapa 6)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any
import uuid

from aco_pso import __version__
from aco_pso.experiments.config import ExperimentConfig
from aco_pso.utils.config import DIRETORIO_RESULTADOS


def generate_experiment_id(prefix: str = "exp") -> str:
    """Gera um identificador único baseado em timestamp UTC + sufixo aleatório."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in prefix)[:24]
    return f"{safe_prefix}_{stamp}_{suffix}"


def collect_environment_metadata() -> dict[str, Any]:
    """Registra versão do projeto, versão do Python e versões das dependências."""
    deps: dict[str, str | None] = {}
    for pkg in ("matplotlib", "numpy", "pytest"):
        try:
            deps[pkg] = importlib_metadata.version(pkg)
        except Exception:
            deps[pkg] = None

    return {
        "project_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": deps,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


class ResultStorage:
    """Gerencia diretórios, exportação CSV/JSON, relatórios e índice de experimentos."""

    def __init__(self, root_dir: str | Path = DIRETORIO_RESULTADOS) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.json"

    def prepare_experiment_dirs(self, experiment_id: str) -> dict[str, Path]:
        """Cria estrutura de subdiretórios sem sobrescrever experimentos existentes."""
        exp_dir = self.root_dir / experiment_id
        if exp_dir.exists():
            experiment_id = f"{experiment_id}_{uuid.uuid4().hex[:4]}"
            exp_dir = self.root_dir / experiment_id

        dirs = {
            "root": exp_dir,
            "raw": exp_dir / "raw",
            "consolidated": exp_dir / "consolidated",
            "plots": exp_dir / "plots",
            "reports": exp_dir / "reports",
        }
        for path in dirs.values():
            path.mkdir(parents=True, exist_ok=True)
        return dirs

    def save_experiment(
        self,
        experiment_data: dict[str, Any],
        config: ExperimentConfig,
        *,
        dirs: dict[str, Path] | None = None,
    ) -> dict[str, Path]:
        """Salva configuração JSON, metadados, CSVs brutos/consolidados e relatório."""
        exp_id = experiment_data["experiment_id"]
        exp_dirs = dirs or self.prepare_experiment_dirs(exp_id)

        # 1. Configuração e metadados JSON
        config_path = exp_dirs["root"] / "config.json"
        config.save(config_path)

        metadata_path = exp_dirs["root"] / "metadata.json"
        metadata_payload = {
            "experiment_id": exp_id,
            "experiment_name": config.experiment_name,
            "algorithm": config.algorithm,
            "num_cities": config.tsp.num_cities,
            "num_runs": config.num_runs,
            "tsp_instance": experiment_data.get("tsp_instance", {}),
            "environment": experiment_data.get("environment", collect_environment_metadata()),
        }
        metadata_path.write_text(
            json.dumps(metadata_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 2. Dados brutos em CSV (execuções individuais)
        runs_csv_path = exp_dirs["raw"] / "runs.csv"
        self._write_runs_csv(runs_csv_path, exp_id, experiment_data.get("algorithms", {}))

        # 3. Históricos de convergência em CSV (por algoritmo)
        for algo_name, algo_data in experiment_data.get("algorithms", {}).items():
            conv_path = exp_dirs["raw"] / f"convergence_{algo_name}.csv"
            self._write_convergence_csv(conv_path, algo_data.get("runs", []))

        # 4. Resumo consolidado em CSV e JSON
        summary_csv_path = exp_dirs["consolidated"] / "summary.csv"
        self._write_summary_csv(summary_csv_path, exp_id, experiment_data.get("algorithms", {}))

        results_json_path = exp_dirs["consolidated"] / "results.json"
        results_json_path.write_text(
            json.dumps(experiment_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # 5. Relatório textual Markdown
        report_md_path = exp_dirs["reports"] / "report.md"
        report_md_path.write_text(
            self._build_markdown_report(experiment_data, config),
            encoding="utf-8",
        )

        # 6. Atualiza índice global
        self._append_to_index(
            {
                "experiment_id": exp_id,
                "experiment_name": config.experiment_name,
                "algorithm": config.algorithm,
                "algorithms_executed": list(experiment_data.get("algorithms", {}).keys()),
                "num_cities": config.tsp.num_cities,
                "num_runs": config.num_runs,
                "created_at_utc": metadata_payload["environment"].get("created_at_utc"),
                "path": str(exp_dirs["root"]),
            }
        )

        return {
            **exp_dirs,
            "config_json": config_path,
            "metadata_json": metadata_path,
            "runs_csv": runs_csv_path,
            "summary_csv": summary_csv_path,
            "results_json": results_json_path,
            "report_md": report_md_path,
        }

    def _write_runs_csv(
        self,
        path: Path,
        experiment_id: str,
        algorithms: dict[str, Any],
    ) -> None:
        fieldnames = [
            "experiment_id",
            "algorithm",
            "run_index",
            "seed",
            "best_distance",
            "iterations",
            "evaluations",
            "total_time_s",
            "tuning_time_s",
            "final_aco_time_s",
            "peak_memory_kb",
            "alpha",
            "beta",
            "rho",
            "q",
            "num_ants",
            "stopped_by",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for algo_name, algo_data in algorithms.items():
                for run in algo_data.get("runs", []):
                    params = run.get("parameters", {})
                    comp = run.get("computational", {})
                    writer.writerow(
                        {
                            "experiment_id": experiment_id,
                            "algorithm": algo_name,
                            "run_index": run.get("run_index"),
                            "seed": run.get("seed"),
                            "best_distance": run.get("best_distance"),
                            "iterations": comp.get("iterations"),
                            "evaluations": comp.get("total_evaluations"),
                            "total_time_s": comp.get("total_time_s"),
                            "tuning_time_s": comp.get("tuning_time_s"),
                            "final_aco_time_s": comp.get("final_aco_time_s"),
                            "peak_memory_kb": comp.get("peak_memory_kb"),
                            "alpha": params.get("alpha"),
                            "beta": params.get("beta"),
                            "rho": params.get("rho"),
                            "q": params.get("q"),
                            "num_ants": params.get("num_ants"),
                            "stopped_by": run.get("stopped_by"),
                        }
                    )

    def _write_convergence_csv(self, path: Path, runs: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["run_index", "iteration", "best_distance", "mean_distance"])
            for run in runs:
                run_idx = run.get("run_index", 0)
                hist_best = run.get("history_best", [])
                hist_mean = run.get("history_mean", [])
                for it, best_val in enumerate(hist_best, start=1):
                    mean_val = hist_mean[it - 1] if it - 1 < len(hist_mean) else ""
                    writer.writerow([run_idx, it, best_val, mean_val])

    def _write_summary_csv(
        self,
        path: Path,
        experiment_id: str,
        algorithms: dict[str, Any],
    ) -> None:
        fieldnames = [
            "experiment_id",
            "algorithm",
            "runs",
            "mean",
            "median",
            "std",
            "variance",
            "min",
            "max",
            "q1",
            "q3",
            "ci95_low",
            "ci95_high",
            "total_time_mean_s",
            "tuning_time_mean_s",
            "final_aco_time_mean_s",
            "total_evaluations_mean",
            "iterations_mean",
            "peak_memory_mean_kb",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for algo_name, algo_data in algorithms.items():
                stats = algo_data.get("statistics", {})
                comp = algo_data.get("computational_summary", {})
                writer.writerow(
                    {
                        "experiment_id": experiment_id,
                        "algorithm": algo_name,
                        "runs": stats.get("count"),
                        "mean": stats.get("mean"),
                        "median": stats.get("median"),
                        "std": stats.get("std"),
                        "variance": stats.get("variance"),
                        "min": stats.get("min"),
                        "max": stats.get("max"),
                        "q1": stats.get("q1"),
                        "q3": stats.get("q3"),
                        "ci95_low": stats.get("ci95_low"),
                        "ci95_high": stats.get("ci95_high"),
                        "total_time_mean_s": comp.get("total_time_mean_s"),
                        "tuning_time_mean_s": comp.get("tuning_time_mean_s"),
                        "final_aco_time_mean_s": comp.get("final_aco_time_mean_s"),
                        "total_evaluations_mean": comp.get("total_evaluations_mean"),
                        "iterations_mean": comp.get("iterations_mean"),
                        "peak_memory_mean_kb": comp.get("peak_memory_mean_kb"),
                    }
                )

    def _build_markdown_report(
        self,
        data: dict[str, Any],
        config: ExperimentConfig,
    ) -> str:
        lines = [
            f"# Relatório do Experimento — `{data['experiment_id']}`",
            "",
            f"- **Nome:** {config.experiment_name}",
            f"- **Modo:** `{config.algorithm}`",
            f"- **Instância TSP:** {config.tsp.num_cities} cidades (seed `{config.tsp.seed}`)",
            f"- **Execuções independentes:** {config.num_runs}",
            "",
            "## Resumo Estatístico das Soluções",
            "",
            "| Algoritmo | Média | Mediana | Desvio Padrão | Melhor | Pior | IC 95% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for algo_name, algo_data in data.get("algorithms", {}).items():
            s = algo_data["statistics"]
            lines.append(
                f"| `{algo_name}` | {s['mean']:.2f} | {s['median']:.2f} | "
                f"{s['std']:.2f} | {s['min']:.2f} | {s['max']:.2f} | "
                f"[{s['ci95_low']:.2f}, {s['ci95_high']:.2f}] |"
            )

        lines.extend(
            [
                "",
                "## Custo Computacional Médio",
                "",
                "| Algoritmo | Tempo Total (s) | Tempo PSO (s) | Tempo ACO Final (s) | Avaliações | Iterações |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for algo_name, algo_data in data.get("algorithms", {}).items():
            c = algo_data["computational_summary"]
            lines.append(
                f"| `{algo_name}` | {c['total_time_mean_s']:.4f} | "
                f"{c['tuning_time_mean_s']:.4f} | {c['final_aco_time_mean_s']:.4f} | "
                f"{c['total_evaluations_mean']:.1f} | {c['iterations_mean']:.1f} |"
            )

        stat_tests = data.get("statistical_tests", {})
        if stat_tests:
            lines.extend(["", "## Testes Estatísticos", ""])
            for label, test_res in stat_tests.items():
                lines.append(f"- **{label}:** {test_res.get('interpretation', '')}")

        return "\n".join(lines) + "\n"

    def _append_to_index(self, entry: dict[str, Any]) -> None:
        records = self.list_experiments()
        records.append(entry)
        self.index_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_experiments(
        self,
        *,
        algorithm: str | None = None,
        num_cities: int | None = None,
    ) -> list[dict[str, Any]]:
        """Lista experimentos armazenados com filtros opcionais por algoritmo e nº de cidades."""
        if not self.index_path.exists():
            return []
        records: list[dict[str, Any]] = json.loads(self.index_path.read_text(encoding="utf-8"))
        if algorithm is not None:
            records = [
                r
                for r in records
                if r.get("algorithm") == algorithm or algorithm in r.get("algorithms_executed", [])
            ]
        if num_cities is not None:
            records = [r for r in records if r.get("num_cities") == num_cities]
        return records

    def load_experiment(self, experiment_id: str) -> dict[str, Any]:
        """Carrega o JSON consolidado completo de um experimento pelo seu ID."""
        results_path = self.root_dir / experiment_id / "consolidated" / "results.json"
        if not results_path.exists():
            raise FileNotFoundError(f"Experimento '{experiment_id}' não encontrado em {self.root_dir}.")
        return json.loads(results_path.read_text(encoding="utf-8"))

    def load_config(self, experiment_id: str) -> ExperimentConfig:
        """Carrega a configuração JSON original de um experimento para reprodução."""
        cfg_path = self.root_dir / experiment_id / "config.json"
        return ExperimentConfig.load(cfg_path)
