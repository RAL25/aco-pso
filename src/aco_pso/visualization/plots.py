"""Geração de gráficos de convergência, dispersão e comparação de desempenho."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aco_pso.utils.config import DIRETORIO_GRAFICOS
from aco_pso.utils.math_helpers import garantir_diretorio


def plotar_comparacao_boxplot(
    classicos: list[float],
    otimizados: list[float],
    n_cidades: int,
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Gera o boxplot comparativo ACO Clássico vs ACO + PSO para N cidades."""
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
    """Gera o gráfico de convergência interna comparativo para N cidades."""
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
    """Gera a curva de convergência do enxame PSO para N cidades."""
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
    """Gera o gráfico de barras comparativo final para todos os tamanhos testados."""
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "grafico_comparacao_geral.png"

    x = range(len(tamanhos))
    width = 0.35

    plt.figure(figsize=(9, 6))
    plt.bar(
        [i - width / 2 for i in x],
        medias_classicas,
        width,
        label="ACO Clássico (Parâmetros Fixos)",
        color="salmon",
    )
    plt.bar(
        [i + width / 2 for i in x],
        medias_otimizadas,
        width,
        label="ACO + PSO (Parâmetros Otimizados)",
        color="lightgreen",
    )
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


# ============================================================
# Gráficos dos scripts clássicos (program-modificado.py / program-modificado1.py)
# ============================================================
def plotar_boxplot_solucoes(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Salva o boxplot das melhores soluções encontradas por número de cidades."""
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


def plotar_boxplot_tempos(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Salva o boxplot dos tempos de execução por número de cidades."""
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


def plotar_barras_media_desvio(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Salva o gráfico de média das soluções com barras de desvio padrão."""
    pasta = garantir_diretorio(output_dir)
    caminho = pasta / "barras_media_desvio.png"

    tamanhos = list(resultados.keys())
    medias = [resultados[n]["estat_solucoes"]["media"] for n in tamanhos]
    desvios = [resultados[n]["estat_solucoes"]["desvio_padrao"] for n in tamanhos]
    labels = [str(n) for n in tamanhos]

    plt.figure(figsize=(9, 6))
    plt.errorbar(labels, medias, yerr=desvios, fmt="o-", capsize=5, linewidth=2)
    plt.title("Média das soluções com desvio padrão")
    plt.xlabel("Número de cidades")
    plt.ylabel("Distância média")
    plt.grid(axis="y")
    plt.savefig(caminho, bbox_inches="tight")
    plt.close()
    print(f"Gráfico '{caminho}' salvo com sucesso!")
    return caminho


def plotar_media_por_iteracao(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> list[Path]:
    """Salva a evolução da média das soluções por iteração para cada instância."""
    pasta = garantir_diretorio(output_dir)
    caminhos = []

    for n, dados in resultados.items():
        historicos = dados["historicos_media"]
        tam = max(len(h) for h in historicos)
        medias = [
            sum(h[i] for h in historicos if i < len(h)) / sum(1 for h in historicos if i < len(h))
            for i in range(tam)
        ]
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
        print(f"Gráfico '{caminho}' salvo com sucesso!")
        caminhos.append(caminho)

    return caminhos


def plotar_melhor_por_iteracao(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> list[Path]:
    """Salva a evolução da melhor distância média por iteração para cada instância."""
    pasta = garantir_diretorio(output_dir)
    caminhos = []

    for n, dados in resultados.items():
        historicos = dados["historicos_melhor"]
        tam = max(len(h) for h in historicos)
        medias = [
            sum(h[i] for h in historicos if i < len(h)) / sum(1 for h in historicos if i < len(h))
            for i in range(tam)
        ]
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
        print(f"Gráfico '{caminho}' salvo com sucesso!")
        caminhos.append(caminho)

    return caminhos


def plotar_media_mediana_moda(
    resultados: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Salva o gráfico de barras comparando média, mediana e moda."""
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
    print(f"Gráfico '{caminho}' salvo com sucesso!")
    return caminho


def plotar_comparacao_barras(
    resultados_aco: dict[int, dict],
    resultados_pso: dict[int, dict],
    output_dir: str | Path = DIRETORIO_GRAFICOS,
) -> Path:
    """Salva o gráfico comparativo de barras entre ACO clássico e ACO + PSO 4D."""
    tamanhos = list(resultados_aco.keys())
    medias_aco = [resultados_aco[n]["estat_solucoes"]["media"] for n in tamanhos]
    medias_pso = [resultados_pso[n]["estat_solucoes"]["media"] for n in tamanhos]
    return plotar_grafico_barras_geral(tamanhos, medias_aco, medias_pso, output_dir=output_dir)
