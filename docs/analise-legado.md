# Análise da Implementação Legada — Projeto ACO-PSO

Este documento registra o levantamento realizado na **Etapa 1.1** sobre os scripts originais preservados em `legacy/`.

## 1. Responsabilidades de cada arquivo legado

| Arquivo | Responsabilidade principal |
| :--- | :--- |
| `legacy/aco-puro.py` | Implementação autocontida do ACO clássico com número fixo de iterações (`NUM_ITERACOES = 100`), seleção por roleta manual (`random.uniform`), geração de cidades em perímetro 1000×1000 com seed `42` e testes para `[10, 20, 50]` cidades. |
| `legacy/program.py` | Versão inicial integrada contendo ACO com critério de parada por estagnação (`X_SEM_MELHORA = 50`, `MAX_ITERACOES = 3000`), PSO clássico 4D (`alpha`, `beta`, `rho`, `q`) com `W = 0.7`, `C1 = 1.5`, `C2 = 1.5`, estatísticas descritivas (`média`, `mediana`, `moda`, `desvio padrão`, `mínimo`, `máximo`) e gráficos exibidos interativamente (`plt.show()`). Ponto de entrada executa `executar_pso` para 50 cidades. |
| `legacy/program-modificado.py` | Evolução de `program.py` com salvamento dos gráficos em arquivos PNG (`graficos/*.png`) usando `tick_labels`, removendo chamadas a `plt.show()`. Ponto de entrada executa apenas `executar_testes()` (ACO clássico com parâmetros fixos) + resumo + gráficos. |
| `legacy/program-modificado1.py` | Evolução de `program-modificado.py` que adiciona `executar_testes_pso()`, medição de tempo por iteração do PSO e `plotar_comparacao_barras()`. Focado no cenário de `100` cidades (`SEEDS_GRAFOS = {100: 1100}`, `PSO_ITERACOES = 5`), executando Fase 1 (ACO fixo) e Fase 2 (ACO + PSO). |
| `legacy/program-modificado2.py` | Versão mais recente e completa do experimento comparativo para `[10, 20, 50, 100]` cidades. Introduz PSO 5D incluindo o número de formigas (`na`), fator de constrição de Clerc (`CHI = 0.729`), `C1 = 2.0`, `C2 = 2.0`, decaimento da inércia (`w_atual *= 0.99`), inicialização mista (estratificada na primeira metade + aleatória na segunda), matriz de distâncias exata com `math.hypot`, proteção para `soma == 0` na roleta e geração dos gráficos comparativos (`boxplot`, `convergencia_aco`, `convergencia_pso` e `grafico_comparacao_geral`). |

## 2. Implementações e funcionalidades preservadas

- **ACO Puro (iterações fixas):** `aco_pso.algorithms.aco.aco_pure` (origem: `aco-puro.py`).
- **ACO com critério de estagnação:** `aco_pso.algorithms.aco.aco_stagnation` (origem: `program-modificado2.py` e variante de `program.py`/`program-modificado1.py`).
- **PSO 5D com constrição de Clerc e inércia decrescente:** `aco_pso.algorithms.pso` (origem: `program-modificado2.py`).
- **PSO 4D clássico:** preservado em `aco_pso.algorithms.pso` e `aco_pso.algorithms.hybrid` para compatibilidade com os testes de `program.py` / `program-modificado1.py`.
- **Problema TSP:** geração de cidades, matriz de distâncias (exata e arredondada) e cálculo de comprimento de rota em `aco_pso.problems.tsp`.
- **Avaliação estatística e resumos tabulares:** `aco_pso.evaluation.statistics`.
- **Visualização e exportação de gráficos PNG:** `aco_pso.visualization.plots`.
- **Orquestração de experimentos comparativos:** `aco_pso.experiments.runner` e interface de linha de comando em `aco_pso.cli`.

## 3. Trechos duplicados identificados e consolidados

- **Geração de cidades, matriz de distâncias e comprimento de rota:** replicados nos 5 arquivos com pequenas variações (arredondamento e limite inferior `0.01`) — unificados em `aco_pso/problems/tsp.py`.
- **Função auxiliar `limitar`:** definida duas vezes dentro do próprio `program.py`, `program-modificado.py` e `program-modificado1.py`, e repetida em `program-modificado2.py` — unificada em `aco_pso/utils/math_helpers.py`.
- **Estruturas do ACO (`inicializar_feromonios`, `construir_rota`, `atualizar_feromonios`, `executar_aco`):** repetidas com alto grau de sobreposição entre os 4 arquivos `program*.py` — organizadas em `aco_pso/algorithms/aco/`.
- **Estruturas do PSO (`Particula`, `criar_enxame`, `atualizar_melhor_*`, `atualizar_velocidade`, `atualizar_posicao`, `executar_pso`):** repetidas em todos os `program*.py` — organizadas em `aco_pso/algorithms/pso/` e integradas ao ACO via `aco_pso/algorithms/hybrid/`.
- **Estatísticas (`calcular_moda`, `calcular_estatisticas`, `imprimir_resumo`) e gráficos (`plotar_*`):** duplicados integralmente entre `program.py`, `program-modificado.py` e `program-modificado1.py` — centralizados em `aco_pso/evaluation/` e `aco_pso/visualization/`.
- **Código comentado morto:** blocos comentados de seleção por torneio e versões antigas de `atualizar_velocidade`/`atualizar_posicao` removidos dos módulos ativos e preservados nos arquivos em `legacy/`.

## 4. Configurações e parâmetros centralizados

Todos os parâmetros globais espalhados no topo dos arquivos legados foram centralizados em `aco_pso/utils/config.py`:

- **Problema TSP:** `TAMANHOS_PROBLEMA`, `TAMANHOS_CIDADES_PURO`, `SEEDS_GRAFOS`, `PERIMETRO`, `NUM_EXECUCOES`.
- **ACO Puro:** `ACO_PURO_ALPHA`, `ACO_PURO_BETA`, `ACO_PURO_RHO`, `ACO_PURO_Q`, `ACO_PURO_NUM_FORMIGAS`, `ACO_PURO_NUM_ITERACOES`, `ACO_PURO_FEROMONIO_INICIAL`.
- **ACO por Estagnação:** `ALFA`, `BETA`, `RHO_FINAL`, `Q`, `FEROMONIO_INICIAL`, `NUM_FORMIGAS_PADRAO`, `X_SEM_MELHORA`, `MAX_ITERACOES`, `USAR_UMA_FORMIGA_POR_CIDADE`, `TAMANHO_TORNEIO`.
- **PSO (Clerc 5D e Clássico 4D):** `NUM_PARTICULAS`, `PSO_ITERACOES`, `PSO_CLASSICO_ITERACOES`, `W`, `W_INICIAL`, `W_DECAIMENTO`, `C1`, `C2`, `C1_CLASSICO`, `C2_CLASSICO`, `CHI`, limites das variáveis (`ALPHA_BOUNDS`, `BETA_BOUNDS`, `RHO_BOUNDS`, `Q_BOUNDS`, `NA_BOUNDS`) e sementes de avaliação.
- **Saída:** `DIRETORIO_RESULTADOS`, `DIRETORIO_GRAFICOS`.

## 5. Observações preservadas para etapas futuras

Para atender estritamente ao critério de conclusão da Etapa 1 (**sem alterações intencionais de comportamento nos algoritmos**), os comportamentos originais abaixo foram preservados integralmente e serão tratados nas Etapas 2 e 3:

- Uso de `random.seed(...)` global dentro das funções de execução e geração.
- Uso compartilhado de `r1` e `r2` entre dimensões na atualização de velocidade do PSO 5D (`program-modificado2.py`).
- Semente fixa (`seed=2026`) na avaliação de todas as partículas do PSO 5D (`program-modificado2.py`).
- Arredondamento discreto de `beta` e `na` na avaliação das partículas.
