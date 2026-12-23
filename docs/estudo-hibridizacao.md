# Estudo Comparativo de Estratégias Híbridas ACO-PSO (Etapa 11)

## 1. Modelo Original vs. Estratégias Experimentais

| Estratégia | Identificador | Mecanismo de Integração | Custo de Tuning Offline |
| :--- | :--- | :--- | :---: |
| **ACO Puro (Referência)** | `aco` | Parâmetros fixos ($\alpha=1.0, \beta=2.0, \rho=0.3, Q=10, na=12$) | Nenhum |
| **ACO-PSO Padrão** | `aco_pso` | PSO ajusta $(\alpha, \beta, \rho, Q, na)$ em sementes de treinamento; ACO executa busca final independente em sementes de validação | Alto |
| **ACO-PSO Dinâmico** | `dynamic_hybrid` | Enxame PSO leve adapta $(\alpha, \beta, \rho, Q)$ online a cada 8 iterações sem reiniciar a matriz de feromônios | Zero (Online) |
| **ACO-PSO Cooperativo** | `cooperative_hybrid` | PSO ajusta parâmetros e alimenta um arquivo elite das 5 melhores rotas encontradas, usado para *warm-start* dos feromônios + reforço elitista no ACO final | Alto (mesmo orçamento do padrão) |

## 2. Protocolo Experimental Equivalente

Executado de forma reproduzível por `python benchmarks/run_hybrid_comparison.py` (dados brutos em `benchmarks/reference_results.json`):
- **Instâncias:** `tsp_10_ref` (10 cidades, seed `1010`), `tsp_20_ref` (20 cidades, seed `2020`) e `tsp_30_ref` (30 cidades, seed `3030`).
- **Repetições:** 5 execuções independentes com sementes de validação pareadas (`1000..1004`), separadas das sementes de treinamento do PSO.
- **Orçamento ACO:** `max_iterations = 80`, `stagnation_limit = 20`.
- **Orçamento PSO:** `num_particles = 6`, `max_iterations = 4`, `stagnation_limit = 3`, inércia `linear_decay`, avaliação de 25 iterações ACO por partícula.

## 3. Resultados Experimentais de Referência

### 3.1. Instância `tsp_10_ref` (10 cidades)

| Estratégia | Média | Desvio Padrão | Melhor | Tempo Médio (s) | Avaliações Médias |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `aco` | 2403.87 | 0.00 | 2403.87 | 0.0220 | 326.4 |
| `aco_pso` | 2403.87 | 0.00 | 2403.87 | 0.4860 | 7503.0 |
| `dynamic_hybrid` | 2413.31 | 21.10 | 2403.87 | 0.0170 | 285.6 |
| `cooperative_hybrid` | 2403.87 | 0.00 | 2403.87 | 0.4710 | 7477.0 |

- **Friedman:** $\chi^2 = 3.0000, p = 0.3916$ (sem diferença significativa — instância pequena saturada no ótimo local `2403.87`).

### 3.2. Instância `tsp_20_ref` (20 cidades)

| Estratégia | Média | Desvio Padrão | Melhor | Tempo Médio (s) | Avaliações Médias |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `aco` | 3052.35 | 7.65 | 3048.93 | 0.1190 | 631.2 |
| `aco_pso` | 3103.18 | 93.01 | 3048.93 | 1.6420 | 9379.0 |
| `dynamic_hybrid` | 3097.44 | 36.87 | 3048.93 | 0.0670 | 396.0 |
| `cooperative_hybrid` | **3048.93** | **0.00** | **3048.93** | 1.6790 | 9351.0 |

- **Friedman:** $\chi^2 = 6.2727, p = 0.0991$. Observa-se estabilidade total (`DP = 0.00`) do modelo cooperativo em todas as 5 execuções.

### 3.3. Instância `tsp_30_ref` (30 cidades)

| Estratégia | Média | Desvio Padrão | Melhor | Tempo Médio (s) | Avaliações Médias |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `aco` | 4852.94 | 45.50 | 4815.77 | 0.2120 | 598.0 |
| `aco_pso` | 4956.02 | 68.41 | 4891.05 | 3.7900 | 10926.0 |
| `dynamic_hybrid` | 5001.08 | 107.64 | 4900.99 | 0.1390 | 446.0 |
| `cooperative_hybrid` | **4819.16** | 69.59 | **4748.42** | 3.5880 | 10915.0 |

- **Friedman:** **diferença estatisticamente significativa** ($\chi^2 = 8.2800, p = 0.0406 < 0.05$), com melhor posto médio para `cooperative_hybrid` (**1.40**).

## 4. Conclusões Científicas

1. **Retorno sobre o custo do PSO:** no `aco_pso` padrão com orçamento reduzido (6 partículas × 4 iterações), descartar todas as rotas construídas durante o tuning desperdiça esforço computacional (~10.900 avaliações) e pode produzir hiperparâmetros com maior variância em validação.
2. **Ganho da cooperação (`cooperative_hybrid`):** reutilizar as melhores rotas encontradas pelo PSO por meio de um arquivo elite (*warm-start* de feromônio + reforço elitista) mantém o mesmo custo computacional do híbrido padrão, mas produz consistentemente as melhores médias e melhores soluções absolutas em 20 e 30 cidades (posto médio 1.40 no teste de Friedman).
3. **Eficiência da adaptação dinâmica (`dynamic_hybrid`):** apresenta o menor custo computacional de todas as abordagens (mais rápida até que o ACO puro em 10, 20 e 30 cidades por convergir em menos avaliações), sendo útil em cenários com orçamento restrito de tempo, embora sujeita a maior variância em instâncias maiores devido ao ruído nas avaliações por janela.
