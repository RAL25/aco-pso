"""Funções utilitárias matemáticas e de sistema de arquivos."""

from pathlib import Path


def limitar(valor: float, minimo: float, maximo: float) -> float:
    """Restringe um valor numérico ao intervalo fechado [minimo, maximo]."""
    return max(minimo, min(valor, maximo))


def garantir_diretorio(caminho: str | Path) -> Path:
    """Garante que o diretório informado exista e retorna seu objeto Path."""
    path = Path(caminho)
    path.mkdir(parents=True, exist_ok=True)
    return path
