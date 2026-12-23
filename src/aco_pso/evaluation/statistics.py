"""Cálculo de estatísticas descritivas e impressão de resumos experimentais."""

from collections import Counter
import statistics


def calcular_moda(valores: list[float]) -> list[float] | str:
    """Calcula a moda dos valores arredondados para 2 casas decimais."""
    valores_arredondados = [round(v, 2) for v in valores]
    contagem = Counter(valores_arredondados)
    maior_frequencia = max(contagem.values())

    if maior_frequencia == 1:
        return "Sem moda"

    return [valor for valor, freq in contagem.items() if freq == maior_frequencia]


def calcular_estatisticas(valores: list[float]) -> dict:
    """Calcula estatísticas descritivas básicas para uma lista de valores."""
    return {
        "media": statistics.mean(valores),
        "mediana": statistics.median(valores),
        "moda": calcular_moda(valores),
        "desvio_padrao": statistics.stdev(valores) if len(valores) > 1 else 0.0,
        "menor": min(valores),
        "maior": max(valores),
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
