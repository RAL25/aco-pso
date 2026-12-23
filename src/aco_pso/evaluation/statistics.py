"""Estatísticas descritivas, testes não-paramétricos e tamanho de efeito (Python puro).

Implementado integralmente com a biblioteca padrão do Python para garantir
compatibilidade total tanto na execução local quanto em WebAssembly (Pyodide).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import math
import statistics
from typing import Any

# Valores críticos t de Student bicaudais para IC 95% (alpha = 0.05) por grau de liberdade
_T_CRIT_95: dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


def _normal_sf(z: float) -> float:
    """Função de sobrevivência 1 - Phi(z) da distribuição normal padrão."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _chi2_sf(x: float, df: int) -> float:
    """P-valor superior P(Chi2_df >= x) via função gama incompleta regularizada."""
    if x <= 0.0:
        return 1.0
    if df <= 0:
        raise ValueError("df deve ser positivo.")
    a = df / 2.0
    z = x / 2.0
    return _gamma_q(a, z)


def _gamma_p(a: float, x: float) -> float:
    """Série de potências para P(a, x) quando x < a + 1."""
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(200):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-12:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_q_cf(a: float, x: float) -> float:
    """Fração contínua (algoritmo de Lentz) para Q(a, x) quando x >= a + 1."""
    gln = math.lgamma(a)
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def _gamma_q(a: float, x: float) -> float:
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p(a, x)))
    return max(0.0, min(1.0, _gamma_q_cf(a, x)))


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    """Calcula o percentil linearmente interpolado (p em [0, 1])."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _average_ranks(values: Sequence[float]) -> tuple[list[float], list[int]]:
    """Atribui postos médios (1-based) lidando com empates e retorna tamanhos de empates."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    return ranks, tie_sizes


def calcular_moda(valores: Sequence[float]) -> list[float] | str:
    """Calcula a moda dos valores arredondados para 2 casas decimais."""
    if not valores:
        return "Sem moda"
    valores_arredondados = [round(v, 2) for v in valores]
    contagem = Counter(valores_arredondados)
    maior_frequencia = max(contagem.values())
    if maior_frequencia == 1:
        return "Sem moda"
    return [valor for valor, freq in contagem.items() if freq == maior_frequencia]


def descriptive_statistics(values: Sequence[float]) -> dict[str, Any]:
    """Calcula o conjunto completo de estatísticas descritivas (Etapa 7.1)."""
    if not values:
        raise ValueError("A lista de valores não pode estar vazia.")

    vals = [float(v) for v in values]
    n = len(vals)
    sorted_vals = sorted(vals)
    mean_val = statistics.mean(vals)
    median_val = statistics.median(vals)
    std_val = statistics.stdev(vals) if n > 1 else 0.0
    var_val = statistics.variance(vals) if n > 1 else 0.0
    q1 = _percentile(sorted_vals, 0.25)
    q3 = _percentile(sorted_vals, 0.75)
    iqr = q3 - q1

    if n > 1:
        t_crit = _T_CRIT_95.get(n - 1, 1.95996)
        margin = t_crit * (std_val / math.sqrt(n))
    else:
        margin = 0.0

    return {
        "count": n,
        "mean": mean_val,
        "median": median_val,
        "mode": calcular_moda(vals),
        "std": std_val,
        "variance": var_val,
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "ci95_margin": margin,
        "ci95_low": mean_val - margin,
        "ci95_high": mean_val + margin,
    }


def effect_sizes(sample_a: Sequence[float], sample_b: Sequence[float]) -> dict[str, Any]:
    """Calcula medidas de tamanho de efeito entre duas amostras (menor é melhor).

    Valores positivos de `cohens_d` e `cliffs_delta` indicam que `sample_b` obteve
    distâncias menores (melhor desempenho) do que `sample_a`.
    """
    a = [float(v) for v in sample_a]
    b = [float(v) for v in sample_b]
    if not a or not b:
        raise ValueError("As amostras não podem ser vazias.")

    mean_a = statistics.mean(a)
    mean_b = statistics.mean(b)
    var_a = statistics.variance(a) if len(a) > 1 else 0.0
    var_b = statistics.variance(b) if len(b) > 1 else 0.0

    denom_df = len(a) + len(b) - 2
    if denom_df > 0:
        pooled_var = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / denom_df
        pooled_std = math.sqrt(pooled_var)
    else:
        pooled_std = 0.0
    cohens_d = (mean_a - mean_b) / pooled_std if pooled_std > 0 else 0.0

    wins_b = 0
    wins_a = 0
    for va in a:
        for vb in b:
            if vb < va:
                wins_b += 1
            elif va < vb:
                wins_a += 1
    cliffs_delta = (wins_b - wins_a) / (len(a) * len(b))

    abs_delta = abs(cliffs_delta)
    if abs_delta < 0.147:
        magnitude = "negligível"
    elif abs_delta < 0.33:
        magnitude = "pequeno"
    elif abs_delta < 0.474:
        magnitude = "médio"
    else:
        magnitude = "grande"

    return {
        "cohens_d": cohens_d,
        "cliffs_delta": cliffs_delta,
        "magnitude": magnitude,
        "relative_improvement_pct": ((mean_a - mean_b) / mean_a * 100.0) if mean_a != 0 else 0.0,
    }


def wilcoxon_signed_rank(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    *,
    name_a: str = "ACO",
    name_b: str = "ACO-PSO",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Teste pareado de Wilcoxon (bicaudal) comparando duas amostras de mesmo tamanho."""
    if len(sample_a) != len(sample_b):
        raise ValueError("As amostras pareadas devem ter o mesmo tamanho.")

    diffs = [float(a) - float(b) for a, b in zip(sample_a, sample_b)]
    non_zero = [d for d in diffs if abs(d) > 1e-12]
    n_eff = len(non_zero)
    eff = effect_sizes(sample_a, sample_b)

    if n_eff == 0:
        return {
            "test": "wilcoxon_signed_rank",
            "n_pairs": len(diffs),
            "n_effective": 0,
            "statistic": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "alpha": alpha,
            "significant": False,
            "rank_biserial": 0.0,
            "effect_size": eff,
            "better_algorithm": "Empate",
            "interpretation": (
                f"Não há diferença entre {name_a} e {name_b} (todas as diferenças pareadas são nulas)."
            ),
        }

    abs_diffs = [abs(d) for d in non_zero]
    ranks, tie_sizes = _average_ranks(abs_diffs)
    w_plus = sum(r for r, d in zip(ranks, non_zero) if d > 0)
    w_minus = sum(r for r, d in zip(ranks, non_zero) if d < 0)
    w_stat = min(w_plus, w_minus)
    total_rank_sum = n_eff * (n_eff + 1) / 2.0
    rank_biserial = (w_plus - w_minus) / total_rank_sum

    # Aproximação exata por enumeração quando n_eff <= 12 sem empates; normal corrigida caso contrário
    if n_eff <= 12 and not tie_sizes:
        # DP para contagem de subconjuntos de {1..n_eff} com soma <= w_stat
        max_sum = int(total_rank_sum)
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for rank_int in range(1, n_eff + 1):
            for s in range(max_sum, rank_int - 1, -1):
                dp[s] += dp[s - rank_int]
        tail_count = sum(dp[: int(math.floor(w_stat)) + 1])
        p_value = min(1.0, 2.0 * tail_count / (2**n_eff))
        mean_w = total_rank_sum / 2.0
        var_w = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0
        z_score = (w_stat - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
    else:
        mean_w = total_rank_sum / 2.0
        tie_corr = sum(t**3 - t for t in tie_sizes) / 48.0
        var_w = n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24.0 - tie_corr
        if var_w <= 0:
            z_score = 0.0
            p_value = 1.0
        else:
            # Correção de continuidade
            z_score = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
            z_score = max(0.0, z_score)
            p_value = min(1.0, 2.0 * _normal_sf(z_score))

    significant = p_value < alpha
    mean_a = statistics.mean(sample_a)
    mean_b = statistics.mean(sample_b)
    if abs(mean_a - mean_b) <= 1e-12:
        better = "Empate"
    else:
        better = name_b if mean_b < mean_a else name_a

    if significant:
        interpretation = (
            f"Diferença estatisticamente significativa (p = {p_value:.4f} < {alpha}), "
            f"com vantagem para {better} (tamanho de efeito {eff['magnitude']}, "
            f"delta de Cliff = {eff['cliffs_delta']:+.3f})."
        )
    else:
        interpretation = (
            f"Sem evidência de diferença estatisticamente significativa "
            f"(p = {p_value:.4f} >= {alpha}; melhor média observada: {better})."
        )

    return {
        "test": "wilcoxon_signed_rank",
        "n_pairs": len(diffs),
        "n_effective": n_eff,
        "statistic": w_stat,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "z_score": z_score,
        "p_value": p_value,
        "alpha": alpha,
        "significant": significant,
        "rank_biserial": rank_biserial,
        "effect_size": eff,
        "better_algorithm": better,
        "interpretation": interpretation,
    }


def friedman_test(
    groups: Mapping[str, Sequence[float]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Teste de Friedman para comparar k >= 3 estratégias em blocos pareados + pós-teste Holm."""
    names = list(groups.keys())
    k = len(names)
    if k < 3:
        raise ValueError("O teste de Friedman requer pelo menos 3 grupos.")

    n = len(groups[names[0]])
    if n < 2:
        raise ValueError("O teste de Friedman requer pelo menos 2 observações pareadas por grupo.")
    if any(len(groups[name]) != n for name in names):
        raise ValueError("Todos os grupos devem ter a mesma quantidade de observações.")

    rank_sums = [0.0] * k
    tie_correction_sum = 0.0
    for block_idx in range(n):
        block_vals = [float(groups[name][block_idx]) for name in names]
        ranks, tie_sizes = _average_ranks(block_vals)
        for j in range(k):
            rank_sums[j] += ranks[j]
        tie_correction_sum += sum(t**3 - t for t in tie_sizes)

    avg_ranks = {names[j]: rank_sums[j] / n for j in range(k)}
    sum_sq_ranks = sum(r**2 for r in rank_sums)
    chi2_raw = (12.0 / (n * k * (k + 1))) * sum_sq_ranks - 3.0 * n * (k + 1)

    denom = 1.0 - (tie_correction_sum / (n * k * (k**2 - 1)))
    statistic = max(0.0, chi2_raw / denom) if denom > 1e-12 else 0.0
    df = k - 1
    p_value = _chi2_sf(statistic, df)
    significant = p_value < alpha

    # Pós-teste pareado (Nemenyi z-score com ajuste de Holm-Bonferroni)
    se = math.sqrt(k * (k + 1) / (6.0 * n))
    raw_pairs: list[dict[str, Any]] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(avg_ranks[names[i]] - avg_ranks[names[j]])
            z = diff / se if se > 0 else 0.0
            p_raw = min(1.0, 2.0 * _normal_sf(z))
            raw_pairs.append(
                {
                    "pair": f"{names[i]} vs {names[j]}",
                    "algo_a": names[i],
                    "algo_b": names[j],
                    "rank_diff": avg_ranks[names[i]] - avg_ranks[names[j]],
                    "z_score": z,
                    "p_raw": p_raw,
                }
            )

    raw_pairs.sort(key=lambda item: item["p_raw"])
    m = len(raw_pairs)
    prev_adj = 0.0
    for idx, item in enumerate(raw_pairs):
        adj = min(1.0, item["p_raw"] * (m - idx))
        adj = max(adj, prev_adj)
        prev_adj = adj
        item["p_holm"] = adj
        item["significant"] = adj < alpha

    best_algo = min(avg_ranks, key=lambda name: avg_ranks[name])
    if significant:
        interpretation = (
            f"O teste de Friedman detectou diferença significativa entre as {k} estratégias "
            f"(chi2 = {statistic:.4f}, p = {p_value:.4f} < {alpha}). "
            f"Melhor posto médio: {best_algo} ({avg_ranks[best_algo]:.2f})."
        )
    else:
        interpretation = (
            f"O teste de Friedman não indicou diferença estatisticamente significativa entre "
            f"as {k} estratégias (chi2 = {statistic:.4f}, p = {p_value:.4f} >= {alpha})."
        )

    return {
        "test": "friedman",
        "k_groups": k,
        "n_blocks": n,
        "statistic": statistic,
        "df": df,
        "p_value": p_value,
        "alpha": alpha,
        "significant": significant,
        "average_ranks": avg_ranks,
        "best_ranked_algorithm": best_algo,
        "posthoc_pairwise": raw_pairs,
        "interpretation": interpretation,
    }


def calcular_estatisticas(valores: Sequence[float]) -> dict[str, Any]:
    """Wrapper compatível com a Etapa 1 + novas métricas descritivas."""
    desc = descriptive_statistics(valores)
    return {
        "media": desc["mean"],
        "mediana": desc["median"],
        "moda": desc["mode"],
        "desvio_padrao": desc["std"],
        "variancia": desc["variance"],
        "menor": desc["min"],
        "maior": desc["max"],
        "q1": desc["q1"],
        "q3": desc["q3"],
        "iqr": desc["iqr"],
        "ci95_low": desc["ci95_low"],
        "ci95_high": desc["ci95_high"],
    }


def imprimir_resumo(resultados: dict[int, dict]) -> None:
    """Imprime o resumo estatístico tabular de soluções, tempos e melhores rotas."""
    print("\n" + "=" * 115)
    print("RESUMO ESTATÍSTICO DAS SOLUÇÕES")
    print("=" * 115)
    print(
        f"{'Cidades':<10}"
        f"{'Média':<15}"
        f"{'Mediana':<15}"
        f"{'Moda':<20}"
        f"{'Desvio Padrão':<18}"
        f"{'Melhor':<15}"
        f"{'Pior':<15}"
    )
    print("-" * 115)

    for n, dados in resultados.items():
        estat = dados["estat_solucoes"]
        print(
            f"{n:<10}"
            f"{estat['media']:<15.2f}"
            f"{estat['mediana']:<15.2f}"
            f"{str(estat['moda']):<20}"
            f"{estat['desvio_padrao']:<18.2f}"
            f"{estat['menor']:<15.2f}"
            f"{estat['maior']:<15.2f}"
        )

    print("\n" + "=" * 115)
    print("RESUMO ESTATÍSTICO DO TEMPO DE EXECUÇÃO")
    print("=" * 115)
    print(
        f"{'Cidades':<10}"
        f"{'Tempo médio (s)':<20}"
        f"{'Mediana (s)':<18}"
        f"{'Desvio Padrão':<18}"
        f"{'Menor tempo':<15}"
        f"{'Maior tempo':<15}"
        f"{'Iterações médias':<18}"
    )
    print("-" * 115)

    for n, dados in resultados.items():
        estat_tempo = dados["estat_tempos"]
        estat_iter = dados["estat_iteracoes"]
        print(
            f"{n:<10}"
            f"{estat_tempo['media']:<20.4f}"
            f"{estat_tempo['mediana']:<18.4f}"
            f"{estat_tempo['desvio_padrao']:<18.4f}"
            f"{estat_tempo['menor']:<15.4f}"
            f"{estat_tempo['maior']:<15.4f}"
            f"{estat_iter['media']:<18.2f}"
        )

    print("\n" + "=" * 115)
    print("MELHORES ROTAS ENCONTRADAS")
    print("=" * 115)

    for n, dados in resultados.items():
        print(f"\nProblema com {n} cidades")
        print(f"Melhor distância: {min(dados['solucoes']):.2f}")
        print(f"Melhor rota: {dados['melhor_rota']}")
        print("Observação: a rota é cíclica, ou seja, a última cidade retorna para a primeira.")
