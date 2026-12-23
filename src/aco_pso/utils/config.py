"""Configurações e parâmetros centralizados dos algoritmos e experimentos."""

from pathlib import Path

# ============================================================
# Configurações Gerais do Problema (TSP) e Experimentos
# ============================================================
PERIMETRO = 1000
NUM_EXECUCOES = 10

TAMANHOS_PROBLEMA = [10, 20, 50, 100]
TAMANHOS_PROBLEMA_CLASSICO = [10, 20, 50]
TAMANHOS_CIDADES_PURO = [10, 20, 50]

SEEDS_GRAFOS = {
    10: 1010,
    20: 2020,
    50: 5050,
    100: 1100,
}

# ============================================================
# Parâmetros do ACO Puro (aco-puro.py — iterações fixas)
# ============================================================
ACO_PURO_NUM_FORMIGAS = 20
ACO_PURO_NUM_ITERACOES = 100
ACO_PURO_ALPHA = 1.0
ACO_PURO_BETA = 2.0
ACO_PURO_RHO = 0.5
ACO_PURO_Q = 100.0
ACO_PURO_FEROMONIO_INICIAL = 0.1
ACO_PURO_SEED_MAPA = 42

# ============================================================
# Parâmetros do ACO com Critério de Parada por Estagnação
# (program.py / program-modificado*.py)
# ============================================================
ALFA = 0.2
BETA = 0.6
RHO_FINAL = 0.2
FEROMONIO_INICIAL = 0.1
Q = 10
NUM_FORMIGAS_PADRAO = 20
TAMANHO_TORNEIO = 2

X_SEM_MELHORA = 50
MAX_ITERACOES = 3000
USAR_UMA_FORMIGA_POR_CIDADE = False

# ============================================================
# Parâmetros do PSO (5D com constrição de Clerc — program-modificado2.py)
# ============================================================
NUM_PARTICULAS = 20
PSO_ITERACOES = 5
C1 = 2.0
C2 = 2.0
CHI = 0.729
W_INICIAL = 1.0
W_DECAIMENTO = 0.99
PSO_SEED_AVALIACAO = 2026
PSO_EXECUCOES_AVALIACAO = 3

# Limites do espaço de busca
ALPHA_BOUNDS = (0.1, 5.0)
BETA_BOUNDS = (0.1, 5.0)
RHO_BOUNDS = (0.01, 0.90)
Q_BOUNDS = (1.0, 100.0)
NA_BOUNDS = (5.0, 50.0)
BETA_MIN_DISCRETO = 1
NA_MIN_DISCRETO = 4

# ============================================================
# Parâmetros do PSO Clássico 4D (program.py / program-modificado1.py)
# ============================================================
PSO_CLASSICO_ITERACOES = 5
W_CLASSICO = 0.7
C1_CLASSICO = 1.5
C2_CLASSICO = 1.5

# ============================================================
# Diretórios padrão de saída
# ============================================================
DIRETORIO_RESULTADOS = Path("results")
DIRETORIO_GRAFICOS = DIRETORIO_RESULTADOS / "graficos"
