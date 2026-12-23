"""Geração de gráficos de convergência, estatística, custo computacional e rotas TSP (Etapa 8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import statistics
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aco_pso.problems.tsp import TSPInstance
from aco_pso.utils.config import DIRETORIO_GRAFICOS
from aco_pso.utils.math_helpers import garantir_diretorio

_ALGO_LABELS = {
    "aco": "ACO Puro",
    "aco_pso": "ACO-PSO (Padrão)",
    "dynamic_hybrid": "ACO-PSO Dinâmico",
    "cooperative_hybrid": "ACO-PSO Cooperativo",
}

_ALGO_COLORS = {
    "aco": "#e07a5f",
    "aco_pso": "#2a9d8f",
    "dynamic_hybrid": "#457b9d",
    "cooperative_hybrid": "#8d5b96",
}


def _label(algo: str) -> str:
    return _ALGO_LABELS.get(algo, algo)


def _color(algo: str, idx: int = 0) -> str:
    fallback = ["#2a9d8f", "#e07a5f", "#457b9d", "#8d5b96", "#e9c46a"]
    return _ALGO_COLORS.get(algo, fallback[idx % len(fallback)])


def _aggregate_curves(curves: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    """Calcula média e desvio padrão por iteração estendendo o último valor de curvas curtas."""
    valid = [list(c) for c in curves if c]
    if not valid:
        return [], []
    max_len = max(len(c) for c in valid)
    means: list[float] = []
    stds: list[float] = []
    for i in range(max_len):
        vals = [c[i] if i < len(c) else c[-1] for c in valid]
        means.append(statistics.mean(vals))
        stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return means, stds


# ============================================================
# 8.1. Gráficos de convergência (com média e dispersão)
# ============================================================
def plot_aco_convergence(
    histories: Sequence[Sequence[float]],
    title: str = "Convergência do ACO",
    output_path: str | Path = DIRETORIO_GRAFICOS / "convergencia_aco.png",
    color: str = "#e07a5f",
) -> Path:
    """Plota curva média de convergência do ACO com faixa de ±1 desvio padrão."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    means, stds = _aggregate_curves(histories)
    xs = list(range(1, len(means) + 1))

    plt.figure(figsize=(9, 5))
    plt.plot(xs, means, color=color, linewidth=2, label="Média da melhor distância")
    if any(s > 0 for s in stds):
        low = [m - s for m, s in zip(means, stds)]
        high = [m + s for m, s in zip(means, stds)]
        plt.fill_between(xs, low, high, color=color, alpha=0.2, label="±1 Desvio Padrão")
    plt.title(title)
    plt.xlabel("Iteração do ACO")
    plt.ylabel("Melhor Distância da Rota")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


def plot_pso_convergence(
    fitness_histories: Sequence[Sequence[float]],
    diversity_histories: Sequence[Sequence[float]] | None = None,
    title: str = "Convergência e Diversidade do PSO",
    output_path: str | Path = DIRETORIO_GRAFICOS / "convergencia_pso.png",
) -> Path:
    """Plota a evolução média do fitness do PSO e opcionalmente a diversidade do enxame."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    means, stds = _aggregate_curves(fitness_histories)
    xs = list(range(1, len(means) + 1))

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(xs, means, color="#264653", linewidth=2, label="Melhor Fitness (Média)")
    if any(s > 0 for s in stds):
        ax1.fill_between(
            xs,
            [m - s for m, s in zip(means, stds)],
            [m + s for m, s in zip(means, stds)],
            color="#264653",
            alpha=0.18,
            label="±1 Desvio Padrão",
        )
    ax1.set_xlabel("Iteração do PSO")
    ax1.set_ylabel("Fitness (Distância Média)", color="#264653")
    ax1.grid(True, linestyle="--", alpha=0.5)

    if diversity_histories:
        div_means, _ = _aggregate_curves(diversity_histories)
        if div_means:
            ax2 = ax1.twinx()
            ax2.plot(
                range(1, len(div_means) + 1),
                div_means,
                color="#e76f51",
                linestyle="--",
                linewidth=1.8,
                label="Diversidade do Enxame",
            )
            ax2.set_ylabel("Diversidade Normalizada", color="#e76f51")
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
        else:
            ax1.legend()
    else:
        ax1.legend()

    plt.title(title)
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_comparative_convergence(
    curves_by_algo: Mapping[str, Sequence[Sequence[float]]],
    title: str = "Convergência Comparativa (Média ± Desvio Padrão)",
    output_path: str | Path = DIRETORIO_GRAFICOS / "convergencia_comparativa.png",
) -> Path:
    """Plota curvas médias de convergência com bandas de dispersão para múltiplos algoritmos."""
    target = Path(output_path)
    garantir_diretorio(target.parent)

    plt.figure(figsize=(10, 5.5))
    for idx, (algo, curves) in enumerate(curves_by_algo.items()):
        means, stds = _aggregate_curves(curves)
        if not means:
            continue
        xs = list(range(1, len(means) + 1))
        col = _color(algo, idx)
        plt.plot(xs, means, color=col, linewidth=2, label=_label(algo))
        if any(s > 0 for s in stds):
            plt.fill_between(
                xs,
                [m - s for m, s in zip(means, stds)],
                [m + s for m, s in zip(means, stds)],
                color=col,
                alpha=0.16,
            )

    plt.title(title)
    plt.xlabel("Iteração do ACO")
    plt.ylabel("Melhor Distância da Rota")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


# ============================================================
# 8.2. Gráficos estatísticos
# ============================================================
def plot_boxplots(
    distances_by_algo: Mapping[str, Sequence[float]],
    title: str = "Distribuição das Melhores Distâncias por Algoritmo",
    output_path: str | Path = DIRETORIO_GRAFICOS / "boxplots_comparativos.png",
) -> Path:
    """Gera boxplots comparativos das soluções finais por algoritmo."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    algos = list(distances_by_algo.keys())
    data = [list(distances_by_algo[a]) for a in algos]
    labels = [_label(a) for a in algos]

    plt.figure(figsize=(9, 5.5))
    bp = plt.boxplot(data, tick_labels=labels, patch_artist=True)
    for idx, (patch, algo) in enumerate(zip(bp["boxes"], algos)):
        patch.set_facecolor(_color(algo, idx))
        patch.set_alpha(0.65)
    plt.title(title)
    plt.ylabel("Distância Total da Rota (Menor é melhor)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


def plot_means_with_ci(
    stats_by_algo: Mapping[str, Mapping[str, Any]],
    title: str = "Médias com Desvio Padrão e IC 95%",
    output_path: str | Path = DIRETORIO_GRAFICOS / "medias_desvio_ic95.png",
) -> Path:
    """Plota barras de média acompanhadas por desvio padrão e intervalo de confiança 95%."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    algos = list(stats_by_algo.keys())
    xs = list(range(len(algos)))
    means = [float(stats_by_algo[a]["mean"]) for a in algos]
    stds = [float(stats_by_algo[a]["std"]) for a in algos]
    cis = [float(stats_by_algo[a].get("ci95_margin", 0.0)) for a in algos]
    colors = [_color(a, i) for i, a in enumerate(algos)]

    plt.figure(figsize=(9.5, 5.5))
    plt.bar(xs, means, width=0.52, color=colors, alpha=0.75, label="Média")
    plt.errorbar(
        [x - 0.08 for x in xs],
        means,
        yerr=stds,
        fmt="none",
        ecolor="#1d3557",
        capsize=5,
        linewidth=1.8,
        label="±1 Desvio Padrão",
    )
    plt.errorbar(
        [x + 0.08 for x in xs],
        means,
        yerr=cis,
        fmt="none",
        ecolor="#e63946",
        capsize=5,
        linewidth=1.8,
        label="IC 95%",
    )
    plt.xticks(xs, [_label(a) for a in algos])
    plt.ylabel("Distância Média da Rota")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


def plot_statistical_tests(
    statistical_tests: Mapping[str, Mapping[str, Any]],
    title: str = "Resumo Visual dos Testes Estatísticos",
    output_path: str | Path = DIRETORIO_GRAFICOS / "testes_estatisticos.png",
) -> Path:
    """Visualiza p-valores (Wilcoxon/Friedman) e linha de significância alpha = 0.05."""
    target = Path(output_path)
    garantir_diretorio(target.parent)

    labels: list[str] = []
    p_values: list[float] = []
    colors: list[str] = []
    for key, res in statistical_tests.items():
        if "p_value" not in res:
            continue
        labels.append(key.replace("_", " "))
        pval = float(res["p_value"])
        p_values.append(pval)
        colors.append("#2a9d8f" if pval < float(res.get("alpha", 0.05)) else "#8d99ae")

    plt.figure(figsize=(9, 4.8))
    if labels:
        ys = list(range(len(labels)))
        plt.barh(ys, p_values, color=colors, alpha=0.85)
        plt.axvline(0.05, color="#e63946", linestyle="--", linewidth=1.8, label="α = 0.05")
        plt.yticks(ys, labels)
        plt.xlim(0.0, 1.05)
        plt.xlabel("p-valor")
        plt.legend()
    plt.title(title)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


# ============================================================
# 8.3. Gráficos computacionais
# ============================================================
def plot_execution_times(
    comp_by_algo: Mapping[str, Mapping[str, Any]],
    title: str = "Custo Computacional: Tempo Médio (Otimização PSO vs ACO Final)",
    output_path: str | Path = DIRETORIO_GRAFICOS / "tempo_execucao.png",
) -> Path:
    """Plota barras empilhadas separando tempo de ajuste do PSO e tempo final do ACO."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    algos = list(comp_by_algo.keys())
    xs = list(range(len(algos)))
    tuning_times = [float(comp_by_algo[a].get("tuning_time_mean_s", 0.0)) for a in algos]
    aco_times = [float(comp_by_algo[a].get("final_aco_time_mean_s", 0.0)) for a in algos]

    plt.figure(figsize=(9, 5))
    plt.bar(xs, aco_times, width=0.5, label="Execução Final ACO (s)", color="#2a9d8f")
    plt.bar(xs, tuning_times, width=0.5, bottom=aco_times, label="Otimização PSO (s)", color="#f4a261")
    plt.xticks(xs, [_label(a) for a in algos])
    plt.ylabel("Tempo Médio (segundos)")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


def plot_objective_evaluations(
    comp_by_algo: Mapping[str, Mapping[str, Any]],
    title: str = "Avaliações Médias da Função Objetivo (Rotas Avaliadas)",
    output_path: str | Path = DIRETORIO_GRAFICOS / "avaliacoes_objetivo.png",
) -> Path:
    """Plota comparação empilhada das avaliações de rota no tuning PSO vs ACO final."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    algos = list(comp_by_algo.keys())
    xs = list(range(len(algos)))
    tuning_evals = [float(comp_by_algo[a].get("tuning_evaluations_mean", 0.0)) for a in algos]
    aco_evals = [float(comp_by_algo[a].get("final_aco_evaluations_mean", 0.0)) for a in algos]

    plt.figure(figsize=(9, 5))
    plt.bar(xs, aco_evals, width=0.5, label="Avaliações ACO Final", color="#457b9d")
    plt.bar(xs, tuning_evals, width=0.5, bottom=aco_evals, label="Avaliações Tuning PSO", color="#e76f51")
    plt.xticks(xs, [_label(a) for a in algos])
    plt.ylabel("Número Médio de Avaliações")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


# ============================================================
# 8.4. Visualização da instância e rota do TSP
# ============================================================
def plot_tsp_route(
    instance: TSPInstance,
    route: Sequence[int],
    *,
    distance: float | None = None,
    title: str | None = None,
    output_path: str | Path = DIRETORIO_GRAFICOS / "melhor_rota_tsp.png",
) -> Path:
    """Desenha as cidades e a melhor rota fechada encontrada para o TSP."""
    target = Path(output_path)
    garantir_diretorio(target.parent)
    dist = distance if distance is not None else instance.route_length(list(route))

    xs = [c[0] for c in instance.cities]
    ys = [c[1] for c in instance.cities]

    plt.figure(figsize=(7.5, 7.5))
    if route:
        closed = list(route) + [route[0]]
        rx = [instance.cities[i][0] for i in closed]
        ry = [instance.cities[i][1] for i in closed]
        plt.plot(rx, ry, color="#2a9d8f", linewidth=1.8, zorder=1, label="Melhor Rota")
        start = route[0]
        plt.scatter(
            [instance.cities[start][0]],
            [instance.cities[start][1]],
            color="#e63946",
            s=90,
            zorder=3,
            label="Cidade Inicial",
        )

    plt.scatter(xs, ys, color="#1d3557", s=45, zorder=2, label="Cidades")
    if instance.num_cities <= 35:
        for idx, (x, y) in enumerate(instance.cities):
            plt.annotate(str(idx), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)

    plot_title = title or f"Melhor Rota TSP ({instance.num_cities} Cidades) — Distância: {dist:.2f}"
    plt.title(plot_title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.savefig(target, bbox_inches="tight")
    plt.close()
    return target


def generate_experiment_plots(
    experiment_data: dict[str, Any],
    tsp_instance: TSPInstance,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> dict[str, Path]:
    """Gera o conjunto completo de gráficos padronizados para um experimento."""
    out = garantir_diretorio(output_dir)
    algos = experiment_data.get("algorithms", {})
    generated: dict[str, Path] = {}

    if not algos:
        return generated

    # Convergência individual e comparativa
    curves_by_algo: dict[str, list[list[float]]] = {}
    distances_by_algo: dict[str, list[float]] = {}
    stats_by_algo: dict[str, dict[str, Any]] = {}
    comp_by_algo: dict[str, dict[str, Any]] = {}

    for algo_name, algo_data in algos.items():
        runs = algo_data.get("runs", [])
        hist_curves = [r.get("history_best", []) for r in runs if r.get("history_best")]
        if hist_curves:
            curves_by_algo[algo_name] = hist_curves
            generated[f"convergence_{algo_name}"] = plot_aco_convergence(
                hist_curves,
                title=f"Convergência — {_label(algo_name)} ({tsp_instance.num_cities} Cidades)",
                output_path=out / f"convergencia_{algo_name}.png",
                color=_color(algo_name),
            )

        pso_curves = [r.get("pso_history_best", []) for r in runs if r.get("pso_history_best")]
        div_curves = [
            r.get("pso_history_diversity", []) for r in runs if r.get("pso_history_diversity")
        ]
        if pso_curves:
            generated[f"pso_convergence_{algo_name}"] = plot_pso_convergence(
                pso_curves,
                diversity_histories=div_curves or None,
                title=f"Convergência do PSO — {_label(algo_name)} ({tsp_instance.num_cities} Cidades)",
                output_path=out / f"convergencia_pso_{algo_name}.png",
            )

        distances_by_algo[algo_name] = algo_data.get("distances", [])
        stats_by_algo[algo_name] = algo_data.get("statistics", {})
        comp_by_algo[algo_name] = algo_data.get("computational_summary", {})

        best_route = algo_data.get("best_route", [])
        if best_route:
            generated[f"tsp_route_{algo_name}"] = plot_tsp_route(
                tsp_instance,
                best_route,
                distance=algo_data.get("best_distance"),
                title=(
                    f"Melhor Rota — {_label(algo_name)} "
                    f"({tsp_instance.num_cities} Cidades | {algo_data.get('best_distance', 0.0):.2f})"
                ),
                output_path=out / f"rota_tsp_{algo_name}.png",
            )

    if len(curves_by_algo) >= 2:
        generated["comparative_convergence"] = plot_comparative_convergence(
            curves_by_algo,
            title=f"Convergência Comparativa ({tsp_instance.num_cities} Cidades)",
            output_path=out / "convergencia_comparativa.png",
        )

    generated["boxplots"] = plot_boxplots(
        distances_by_algo,
        title=f"Dispersão das Soluções ({tsp_instance.num_cities} Cidades)",
        output_path=out / "boxplots_solucoes.png",
    )
    generated["means_ci"] = plot_means_with_ci(
        stats_by_algo,
        title=f"Média, Desvio Padrão e IC 95% ({tsp_instance.num_cities} Cidades)",
        output_path=out / "medias_desvio_ic95.png",
    )
    generated["execution_times"] = plot_execution_times(
        comp_by_algo,
        title=f"Tempo de Execução — Otimização vs Busca Final ({tsp_instance.num_cities} Cidades)",
        output_path=out / "tempo_execucao.png",
    )
    generated["objective_evaluations"] = plot_objective_evaluations(
        comp_by_algo,
        title=f"Avaliações da Função Objetivo ({tsp_instance.num_cities} Cidades)",
        output_path=out / "avaliacoes_objetivo.png",
    )

    stat_tests = experiment_data.get("statistical_tests", {})
    if stat_tests:
        generated["statistical_tests"] = plot_statistical_tests(
            stat_tests,
            output_path=out / "testes_estatisticos.png",
        )

    return generated


# ============================================================
# Funções legadas preservadas para compatibilidade (Etapa 1)
# ============================================================
def plotar_comparacao_boxplot(
    classicos: list[float],
    otimizados: list[float],
    n_cidades: int,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / f"comparacao_boxplot_{n_cidades}_cidades.png"
    plt.figure(figsize=(7, 5))
    plt.boxplot([classicos, otimizados], tick_labels=["ACO Clássico", "ACO + PSO"])
    plt.title(f"Dispersão dos Resultados ({n_cidades} Cidades - {len(classicos)} Execuções)")
    plt.ylabel("Distância Total da Rota")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' gerado com sucesso!")
    return caminho


def plotar_convergencia_aco_comparativo(
    hist_classico: list[float],
    hist_otimizado: list[float],
    n_cidades: int,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / f"convergencia_aco_{n_cidades}_cidades.png"
    plt.figure(figsize=(9, 5))
    plt.plot(hist_classico, color="salmon", linewidth=2, label="ACO Clássico (Fixo)")
    plt.plot(hist_otimizado, color="forestgreen", linewidth=2, label="ACO + PSO (Otimizado)")
    plt.title(f"Evolução da Rota Passo a Passo ({n_cidades} Cidades)")
    plt.xlabel("Iterações Internas do ACO")
    plt.ylabel("Distância da Rota")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' gerado com sucesso!")
    return caminho


def plotar_convergencia_pso(
    historico_pso: list[float],
    n_cidades: int,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / f"convergencia_pso_{n_cidades}_cidades.png"
    plt.figure(figsize=(7, 4))
    plt.plot(historico_pso, color="blue", linewidth=2, label="Busca de Parâmetros")
    plt.title(f"Evolução do Enxame PSO ({n_cidades} Cidades)")
    plt.xlabel("Iteração do PSO")
    plt.ylabel("Fitness Médio")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' gerado com sucesso!")
    return caminho


def plotar_grafico_barras_geral(
    tamanhos: list[int],
    medias_classicas: list[float],
    medias_otimizadas: list[float],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "grafico_comparacao_geral.png"
    x = range(len(tamanhos))
    width = 0.35
    plt.figure(figsize=(9, 6))
    plt.bar([i - width / 2 for i in x], medias_classicas, width, label="ACO Clássico (Parâmetros Fixos)", color="salmon")
    plt.bar([i + width / 2 for i in x], medias_otimizadas, width, label="ACO + PSO (Parâmetros Otimizados)", color="lightgreen")
    plt.xlabel("Dimensão do Problema", fontsize=12)
    plt.ylabel("Distância Média da Rota (Menor é melhor)", fontsize=12)
    plt.title("Comparação Global de Desempenho: ACO Clássico vs ACO + PSO", fontsize=14)
    plt.xticks(list(x), [f"{n} Cidades" for n in tamanhos])
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"\nGráfico histórico geral '{caminho}' gerado com sucesso!")
    return caminho


def plotar_boxplot_solucoes(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "boxplot_solucoes.png"
    dados_boxplot = [dados["solucoes"] for dados in resultados.values()]
    labels = [f"{n} cidades" for n in resultados.keys()]
    plt.figure(figsize=(9, 6))
    plt.boxplot(dados_boxplot, tick_labels=labels)
    plt.title("Boxplot das melhores soluções encontradas")
    plt.xlabel("Tamanho do problema")
    plt.ylabel("Distância da melhor rota")
    plt.grid(True)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' salvo com sucesso!")
    return caminho


def plotar_boxplot_tempos(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "boxplot_tempos.png"
    dados_boxplot = [dados["tempos"] for dados in resultados.values()]
    labels = [f"{n} cidades" for n in resultados.keys()]
    plt.figure(figsize=(9, 6))
    plt.boxplot(dados_boxplot, tick_labels=labels)
    plt.title("Boxplot dos tempos de execução")
    plt.xlabel("Tamanho do problema")
    plt.ylabel("Tempo em segundos")
    plt.grid(True)
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' salvo com sucesso!")
    return caminho


def plotar_barras_media_desvio(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "barras_media_desvio.png"
    tamanhos = list(resultados.keys())
    medias = [resultados[n]["estat_solucoes"]["media"] for n in tamanhos]
    desvios = [resultados[n]["estat_solucoes"]["desvio_padrao"] for n in tamanhos]
    plt.figure(figsize=(9, 6))
    plt.errorbar([str(n) for n in tamanhos], medias, yerr=desvios, fmt="o-", capsize=5, linewidth=2)
    plt.title("Média das soluções com desvio padrão")
    plt.xlabel("Número de cidades")
    plt.ylabel("Distância média")
    plt.grid(axis="y")
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' salvo com sucesso!")
    return caminho


def plotar_media_por_iteracao(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> list[Path]:
    pasta = garantir_diretorio(output_dir)
    caminhos = []
    for n, dados in resultados.items():
        historicos = dados["historicos_media"]
        tam = max(len(h) for h in historicos)
        medias = [sum(h[i] for h in historicos if i < len(h)) / sum(1 for h in historicos if i < len(h)) for i in range(tam)]
        caminho = pasta / f"media_por_iteracao_{n}_cidades.png"
        plt.figure(figsize=(9, 6))
        plt.plot(range(1, tam + 1), medias, linewidth=2, label="Média")
        plt.title(f"Média das soluções por iteração ({n} cidades)")
        plt.xlabel("Iteração")
        plt.ylabel("Distância média")
        plt.grid(True)
        plt.legend()
        plt.savefig(caminho, bbox_inches="tight")
        plt.close()
        caminhos.append(caminho)
    return caminhos


def plotar_melhor_por_iteracao(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> list[Path]:
    pasta = garantir_diretorio(output_dir)
    caminhos = []
    for n, dados in resultados.items():
        historicos = dados["historicos_melhor"]
        tam = max(len(h) for h in historicos)
        medias = [sum(h[i] for h in historicos if i < len(h)) / sum(1 for h in historicos if i < len(h)) for i in range(tam)]
        caminho = pasta / f"melhor_por_iteracao_{n}_cidades.png"
        plt.figure(figsize=(9, 6))
        plt.plot(range(1, tam + 1), medias, linewidth=2, label="Melhor média")
        plt.title(f"Melhor solução média por iteração ({n} cidades)")
        plt.xlabel("Iteração")
        plt.ylabel("Melhor distância")
        plt.grid(True)
        plt.legend()
        plt.savefig(caminho, bbox_inches="tight")
        plt.close()
        caminhos.append(caminho)
    return caminhos


def plotar_media_mediana_moda(resultados: dict[int, dict], output_dir: str | Path = DIRETORIO_GRAFICOS) -> Path:
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "media_mediana_moda.png"
    tamanhos = list(resultados.keys())
    medias, medianas, modas = [], [], []
    for n in tamanhos:
        e = resultados[n]["estat_solucoes"]
        medias.append(e["media"])
        medianas.append(e["mediana"])
        m = e["moda"]
        modas.append(0 if m == "Sem moda" else (m[0] if isinstance(m, list) else m))
    x = range(len(tamanhos))
    w = 0.25
    plt.figure(figsize=(9, 6))
    plt.bar([i - w for i in x], medias, w, label="Média")
    plt.bar(list(x), medianas, w, label="Mediana")
    plt.bar([i + w for i in x], modas, w, label="Moda")
    plt.xticks(list(x), [str(n) for n in tamanhos])
    plt.xlabel("Número de cidades")
    plt.ylabel("Distância")
    plt.title("Média, Mediana e Moda")
    plt.grid(axis="y")
    plt.legend()
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    return caminho


def plotar_comparacao_barras(
    resultados_aco: dict[int, dict],
    resultados_pso: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    tamanhos = list(resultados_aco.keys())
    medias_aco = [resultados_aco[n]["estat_solucoes"]["media"] for n in tamanhos]
    medias_pso = [resultados_pso[n]["estat_solucoes"]["media"] for n in tamanhos]
    return plotar_grafico_barras_geral(tamanhos, medias_aco, medias_pso, output_dir=output_dir)
