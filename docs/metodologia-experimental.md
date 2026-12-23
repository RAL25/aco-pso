# Metodologia Experimental, Métricas e Limitações

## 1. Procedimentos de Avaliação

Para garantir comparações justas e reproduzíveis entre ACO Puro e as estratégias híbridas ACO-PSO:

1. **Instâncias controladas:** cada instância TSP é gerada deterministicamente por `TSPInstance.generate(num_cities, seed, perimeter)` utilizando um `random.Random(seed)` isolado. Instâncias de referência estão armazenadas em `benchmarks/instances/`.
2. **Separação de sementes (Treinamento vs. Validação):**
   - Na otimização pelo PSO, as partículas avaliam o ACO em sementes de treinamento (`base_seed + 10000 + run_index * 100 + k`).
   - Na execução final de avaliação, todas as estratégias utilizam exatamente as mesmas sementes de validação pareadas (`base_seed + run_index`), garantindo equivalência estatística entre os blocos.
3. **Reprodutibilidade completa:** cada experimento registra sua configuração integral (`config.json`), a versão do projeto, a versão do Python e das dependências (`metadata.json`), permitindo repetição exata via `python -m aco_pso run --config <caminho>`.

---

## 2. Métricas Estatísticas (Etapa 7)

Implementadas integralmente em Python puro (`aco_pso.evaluation.statistics`):

- **Descritivas:** média, mediana, moda (arredondada a 2 casas), desvio padrão amostral, variância, mínimo, máximo, quartis ($Q_1$, $Q_3$), amplitude interquartil (IQR) e intervalo de confiança de 95% via distribuição *t* de Student.
- **Teste de Wilcoxon (Signed-Rank):** teste pareado não-paramétrico bicaudal para comparar ACO Puro contra cada estratégia híbrida. Usa enumeração exata para $n_{\text{efetivo}} \le 12$ sem empates e aproximação normal com correção de empates e continuidade nos demais casos.
- **Teste de Friedman + Pós-teste de Holm-Bonferroni:** aplicado automaticamente quando $k \ge 3$ estratégias são comparadas simultaneamente em blocos pareados, calculando postos médios, estatística $\chi^2_F$ (com correção de empates) e comparações par a par ajustadas.
- **Tamanho de efeito:** *d* de Cohen, *delta* de Cliff ($\delta \in [-1, 1]$, classificado em *negligível*, *pequeno*, *médio* ou *grande*), correlação *rank-biserial* e ganho percentual relativo.

---

## 3. Métricas Computacionais

Implementadas em `aco_pso.evaluation.computational`:

- **Tempo total de execução (`total_time_s`):** tempo de relógio completo de cada execução.
- **Decomposição de tempo:** separação explícita entre **tempo de otimização do PSO** (`tuning_time_s`) e **tempo da busca final do ACO** (`final_aco_time_s`).
- **Avaliações da função objetivo:** contagem exata de rotas avaliadas durante o tuning (`tuning_evaluations`) e durante o ACO final (`final_aco_evaluations`), permitindo mensurar o *overhead* real de otimização de hiperparâmetros.
- **Iterações e Memória:** número de iterações até convergência/parada e pico de alocação de memória em KB via `tracemalloc` (quando disponível localmente) ou JS Heap (quando exposto pelo navegador).

---

## 4. Limitações Conhecidas

### 4.1. Limitações do ambiente de navegador (Pyodide / WebAssembly)
- **Desempenho em thread única:** embora o Pyodide rode em um Web Worker (sem congelar a interface), Python em WebAssembly executa cerca de 3× a 6× mais lento do que CPython nativo. Recomenda-se limitar execuções no navegador a **10–30 cidades** com orçamentos moderados de PSO; para instâncias grandes (`50–100+` cidades e `10–30` execuções), utilize a CLI local.
- **Download inicial:** a primeira abertura da página baixa o runtime Pyodide via CDN (~10–15 MB, posteriormente armazenado em cache pelo navegador).
- **Memória e persistência:** o histórico web utiliza `localStorage` (limitado a ~5 MB por origem, mantendo os 25 experimentos mais recentes). Para grandes volumes de dados, exporte em JSON/CSV.
- **Métrica de memória no navegador:** `performance.memory` é uma API não padronizada disponível apenas em navegadores baseados em Chromium (exibida como `N/D` em Firefox/Safari).

### 4.2. Limitações algorítmicas
- O custo computacional do **ACO-PSO Padrão** e do **ACO-PSO Cooperativo** é significativamente maior que o do ACO Puro em número total de avaliações de rota, pois cada partícula executa múltiplas rodadas curtas do ACO. Esse custo tende a se justificar em instâncias maiores ou quando os parâmetros otimizados são reutilizados em múltiplas instâncias semelhantes.
- O **ACO-PSO Dinâmico** reduz drasticamente o custo computacional (sem fase offline de PSO), mas suas avaliações por janela sofrem ruído estocástico maior porque os feromônios evoluem continuamente entre partículas.

---

## 5. Resultados Experimentais de Referência

Os resultados numéricos obtidos nas instâncias padronizadas (`benchmarks/instances/`) e a comparação científica entre todas as 4 estratégias estão registrados em [estudo-hibridizacao.md](estudo-hibridizacao.md) e em [benchmarks/reference_results.json](../benchmarks/reference_results.json).
