# Documentação Técnica e Arquitetura — Projeto ACO-PSO

## 1. Visão Geral da Arquitetura

O projeto adota layout `src/` com separação estrita entre **núcleo algorítmico em Python puro** (compatível tanto com execução local quanto com Pyodide/WebAssembly) e **camadas de interface/visualização**:

```text
src/aco_pso/
├── problems/
│   └── tsp.py               # TSPInstance, geração determinística, matriz simétrica e validação de rotas
├── algorithms/
│   ├── aco/
│   │   ├── pheromone.py     # PheromoneMatrix (inicialização, evaporação, depósito, reforço elite)
│   │   ├── ant.py           # Ant (construção de rotas e cálculo de probabilidades de transição)
│   │   ├── solver.py        # ACOConfig, ACOResult, AntColonyOptimization (RNG isolado e callbacks)
│   │   ├── aco_pure.py      # Variante legada de iterações fixas
│   │   └── aco_stagnation.py# Variante legada por estagnação
│   ├── pso/
│   │   ├── particle.py      # VariableSpec, Particle N-dimensional (contínuo/discreto + cache key)
│   │   └── pso.py           # PSOConfig, PSOResult, ParticleSwarmOptimization + diversidade do enxame
│   └── hybrid/
│       ├── aco_pso.py       # HybridACOPSO (ajuste offline de hiperparâmetros + busca final separada)
│       ├── dynamic.py       # DynamicHybridACOPSO (adaptação online por janelas via PSO)
│       └── cooperative.py   # CooperativeHybridACOPSO (arquivo elite + warm-start de feromônio)
├── evaluation/
│   ├── statistics.py        # Estatísticas descritivas, Wilcoxon, Friedman + Holm, Cliff's delta, Cohen's d
│   └── computational.py     # Tempo total/PSO/ACO, avaliações da função objetivo e MemoryTracker
├── experiments/
│   ├── config.py            # ExperimentConfig e TSPConfig (JSON serializável)
│   ├── storage.py           # ResultStorage (CSV, JSON, Markdown, index.json, metadados)
│   └── runner.py            # ExperimentRunner (execução pareada e reprodutível)
├── visualization/
│   └── plots.py             # Gráficos Matplotlib (desktop/CLI — excluído do bundle Pyodide)
├── utils/
│   ├── config.py            # Constantes e limites padrão centralizados
│   └── math_helpers.py      # Funções auxiliares (limitar, garantir_diretorio)
├── web_bridge.py            # Sessão incremental (gerador) e exportação CSV para Web Worker/Pyodide
├── cli.py                   # Interface de linha de comando (`aco-pso`)
└── __main__.py              # Suporte a `python -m aco_pso`
```

---

## 2. Funcionamento dos Algoritmos

### 2.1. Problema do Caixeiro-Viajante (`TSPInstance`)
- Representa $N$ cidades em um plano bidimensional $[0, P] \times [0, P]$.
- Utiliza `random.Random(seed)` isolado para gerar coordenadas reproduzíveis sem poluir o gerador global.
- Pré-calcula a matriz simétrica de distâncias euclidianas ($d_{ij} = d_{ji}$, $d_{ii} = 0$).

### 2.2. Ant Colony Optimization (`AntColonyOptimization`)
1. Inicializa a matriz `PheromoneMatrix` com $\tau_0$.
2. A cada iteração, cada `Ant` inicia em uma cidade sorteada e constrói uma rota completa escolhendo a próxima cidade não visitada $j$ a partir de $i$ com probabilidade:
   $$p_{ij} = \frac{\tau_{ij}^\alpha \cdot \eta_{ij}^\beta}{\sum_{k \in \mathcal{N}_i} \tau_{ik}^\alpha \cdot \eta_{ik}^\beta}, \quad \eta_{ij} = \frac{1}{d_{ij}}$$
3. Atualiza a melhor solução global e registra `history_best` e `history_mean`.
4. Evapora feromônios: $\tau_{ij} \leftarrow \max(\tau_{\min}, (1 - \rho)\tau_{ij})$.
5. Deposita feromônios de todas as formigas ($\Delta\tau = Q / L_k$) e opcionalmente reforça a melhor rota global (`elitist_weight`).
6. Encerra ao atingir `max_iterations`, `stagnation_limit` iterações sem melhoria ou sinal de cancelamento (`should_stop`).

### 2.3. Particle Swarm Optimization (`ParticleSwarmOptimization`)
Correções e melhorias implementadas na Etapa 3:
- **RNG isolado:** instância própria de `random.Random(seed)` totalmente desacoplada do ACO.
- **Aleatoriedade por dimensão:** `r1` e `r2` são amostrados independentemente para cada variável do espaço de busca.
- **Estratégias de inércia/constrição:**
  - `clerc`: $v_d \leftarrow \chi \cdot \big(v_d + c_1 r_1 (pbest_d - x_d) + c_2 r_2 (gbest_d - x_d)\big)$
  - `linear_decay`: $w(t)$ decai linearmente de `w_start` até `w_end`
  - `exponential_decay`: $w(t) = \max(w_{\text{end}}, w_{\text{start}} \cdot \gamma^t)$
  - `constant`: $w(t) = w_{\text{start}}$
- **Limitação de velocidade e fronteiras:** $|v_d| \le v_{\text{max\_ratio}} \cdot (high_d - low_d)$ com amortecimento reflexivo ao tocar fronteiras.
- **Variáveis contínuas e discretas + cache:**

| Parâmetro | Tipo | Intervalo Permitido | Papel no ACO |
| :--- | :--- | :---: | :--- |
| `alpha` ($\alpha$) | Contínuo | `[0.1, 5.0]` | Peso do feromônio |
| `beta` ($\beta$) | Contínuo | `[0.1, 5.0]` | Peso da visibilidade heurística |
| `rho` ($\rho$) | Contínuo | `[0.01, 0.90]` | Taxa de evaporação |
| `q` ($Q$) | Contínuo | `[1.0, 100.0]` | Constante de depósito |
| `num_ants` ($na$) | Discreto (inteiro) | `[5, 50]` | Quantidade de formigas |

  As avaliações são cacheadas pela chave decodificada (`cache_key`), evitando execuções redundantes do ACO causadas por arredondamento de variáveis discretas ou colisão em limites.
- **Critérios de parada e diversidade:** suporta `max_iterations` e `stagnation_limit`, além de registrar a diversidade espacial normalizada (distância euclidiana média ao centroide em $[0, 1]^D$).

### 2.4. Estratégias Híbridas ACO-PSO
1. **ACO-PSO Padrão (`HybridACOPSO`):** separa explicitamente a fase de ajuste (PSO avaliando o ACO sobre `training_seeds`) da fase de busca final (ACO rodando sobre `validation_seeds` distintas).
2. **ACO-PSO Dinâmico (`DynamicHybridACOPSO`):** ajusta `(alpha, beta, rho, q)` online durante uma única execução do ACO a cada `adaptation_interval` iterações usando feedback de melhoria da janela, mantendo os feromônios acumulados.
3. **ACO-PSO Cooperativo (`CooperativeHybridACOPSO`):** coleta um arquivo elite das melhores rotas encontradas durante a fase do PSO e utiliza-as para realizar *warm-start* na matriz de feromônios da busca final, combinado com reforço elitista.

---

## 3. Gerenciamento de Experimentos e Arquitetura WebAssembly

- **Local:** `ExperimentRunner` + `ResultStorage` gravam configurações, metadados de ambiente, CSVs brutos/consolidados, JSON e gráficos PNG sob identificadores únicos (`<nome>_YYYYMMDD_HHMMSS_<hex>`).
- **WebAssembly (Pyodide):** `scripts/build_web_bundle.py` empacota os módulos Python puros (excluindo `visualization/` e `cli.py`) em `web/py/aco_pso_pkg.json`. O `web/js/worker.js` carrega o Pyodide em segundo plano e conduz `InteractiveExperimentSession.step_json()` passo a passo, garantindo UI responsiva com pausa, retomada e interrupção sem exigir `SharedArrayBuffer`.
