"""Empacota os módulos Python puros de `src/aco_pso/` para execução no Pyodide.

Gera `web/py/aco_pso_pkg.json` contendo apenas módulos compatíveis com WebAssembly
(excluindo módulos que dependem de Matplotlib/desktop), permitindo carregamento
em uma única requisição HTTP pelo Web Worker no GitHub Pages.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_PKG = ROOT / "src" / "aco_pso"
OUTPUT_BUNDLE = ROOT / "web" / "py" / "aco_pso_pkg.json"

EXCLUDED_PARTS = {"__pycache__", "visualization"}
EXCLUDED_FILES = {"cli.py", "__main__.py"}


def build_bundle() -> Path:
    files: dict[str, str] = {}
    for py_file in sorted(SRC_PKG.rglob("*.py")):
        rel = py_file.relative_to(ROOT / "src")
        if any(part in EXCLUDED_PARTS for part in rel.parts):
            continue
        if py_file.name in EXCLUDED_FILES:
            continue
        files[rel.as_posix()] = py_file.read_text(encoding="utf-8")

    OUTPUT_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_BUNDLE.write_text(
        json.dumps({"files": files}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Bundle Pyodide gerado em '{OUTPUT_BUNDLE}' ({len(files)} módulos Python puros).")
    return OUTPUT_BUNDLE


if __name__ == "__main__":
    build_bundle()
