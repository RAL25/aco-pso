# ACO-PSO — Otimização Híbrida para o Problema do Caixeiro-Viajante (TSP)

Aplicação modular, testável e reproduzível para estudar, executar e comparar algoritmos de **Otimização por Colônia de Formigas (ACO)**, **Otimização por Enxame de Partículas (PSO)** e **estratégias híbridas ACO-PSO** aplicados ao Problema do Caixeiro-Viajante (TSP).

O projeto oferece duas formas de utilização:

1. **Execução local (Python / CLI):** experimentos reprodutíveis em terminal com exportação estruturada (CSV, JSON, Markdown) e gráficos em alta resolução via Matplotlib.
2. **Execução no navegador (GitHub Pages + Pyodide / WebAssembly):** interface web estática que executa o mesmo núcleo Python diretamente no navegador dentro de um Web Worker, sem backend.

- **[🚀 Acessar aplicação ACO-PSO](https://ral25.github.io/aco-pso/)**

---

## Requisitos

- **Execução local:** Python `>= 3.10`, `matplotlib >= 3.8`, `numpy >= 1.26` (e `pytest >= 8.0` para desenvolvimento).
- **Execução no navegador:** navegador moderno com suporte a WebAssembly e Web Workers (Chrome, Firefox, Edge ou Safari).

---

## Instalação Local

```bash
git clone <url-do-repositorio>
cd aco-pso

python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

pip install -e ".[dev]"
```

> Alternativamente, se não quiser instalar em modo editável: `pip install -r requirements.txt` e execute com `PYTHONPATH=src python -m aco_pso`.

---

## Execução pelo Terminal (CLI)

### Modo padronizado (`run`) — Recomendado

Executa o algoritmo escolhido, calcula estatísticas descritivas, testes não-paramétricos (Wilcoxon e Friedman), métricas de custo computacional e salva resultados estruturados em `results/<experiment_id>/`.

```bash
# Comparativo padrão (ACO Puro vs ACO-PSO) para 20 cidades
python -m aco_pso run --algoritmo comparative --cidades 20 --execucoes 5

# Comparação científica de todas as 4 estratégias (com teste de Friedman)
python -m aco_pso run --algoritmo all_strategies --cidades 20 --execucoes 5

# Execução a partir de arquivo JSON de configuração
python -m aco_pso run --config exemplo_config.json

# Listar experimentos salvos no índice local
python -m aco_pso list
```

### Modos legados (compatibilidade com a Etapa 1)

```bash
python -m aco_pso hybrid --tamanhos 10 20 --execucoes 5 --pso-iteracoes 5
python -m aco_pso hybrid-classico --tamanhos 10 --execucoes 5
python -m aco_pso aco --tamanhos 10 20 --execucoes 5
python -m aco_pso aco-puro --tamanhos 10 20 --execucoes 5
```

### Exemplo de arquivo de configuração JSON

```json
{
  "experiment_name": "comparativo_20c",
  "algorithm": "comparative",
  "num_runs": 5,
  "base_seed": 1000,
  "tsp": {
    "num_cities": 20,
    "seed": 2020,
    "perimeter": 1000
  },
  "aco": {
    "alpha": 1.0,
    "beta": 2.0,
    "rho": 0.3,
    "q": 10.0,
    "num_ants": 20,
    "initial_pheromone": 0.1,
    "max_iterations": 200,
    "stagnation_limit": 40
  },
  "pso": {
    "num_particles": 10,
    "max_iterations": 10,
    "stagnation_limit": 5,
    "inertia_strategy": "linear_decay",
    "w_start": 0.9,
    "w_end": 0.4,
    "c1": 2.05,
    "c2": 2.05,
    "chi": 0.7298,
    "use_cache": true,
    "seed": 42
  },
  "generate_plots": true,
  "save_results": true
}
```

---

## Interface Web & Versão WebAssembly (Pyodide)

### Testando localmente no navegador

1. Gere (ou atualize) o bundle Python puro para o Pyodide:
   ```bash
   python scripts/build_web_bundle.py
   ```
2. Sirva a pasta `web/` com um servidor HTTP estático:
   ```bash
   python -m http.server 8000 --directory web
   ```
3. Acesse `http://localhost:8000` no navegador.

### Publicação no GitHub Pages

O workflow `.github/workflows/pages.yml` gera automaticamente `web/py/aco_pso_pkg.json` e publica o diretório `web/` no GitHub Pages a cada push na branch `main`. Basta ativar **Settings → Pages → Source: GitHub Actions** no repositório.

### Recursos da Interface Web

- **7 seções:** Início (com presets), Configurar (modo simplificado/avançado + validação + JSON), Acompanhamento ao Vivo (mapa TSP + curvas + Pausar/Continuar/Interromper), Resultados (estatísticas + Wilcoxon/Friedman + custo computacional), Gráficos (PNG), Histórico (`localStorage` com comparação lado a lado) e Guia Educativo.

---

## Exportação e Estrutura dos Resultados

Cada execução local salva os arquivos em `results/<experiment_id>/` sem sobrescrever experimentos anteriores:

```text
results/<experiment_id>/
├── config.json                  # Configuração exata para reprodução
├── metadata.json                # Versões do projeto, Python, dependências e instância TSP
├── raw/
│   ├── runs.csv                 # Métricas e parâmetros de cada execução individual
│   └── convergence_<algo>.csv   # Histórico iteração a iteração
├── consolidated/
│   ├── summary.csv              # Estatísticas descritivas e custo computacional consolidado
│   └── results.json             # Objeto JSON completo do experimento
├── plots/                       # Gráficos PNG (convergência, boxplots, IC 95%, custo, rota TSP)
└── reports/
    └── report.md                # Relatório resumido em Markdown
```

---

## Testes Automatizados

```bash
# Com Pytest
pytest -v

# Ou usando unittest da biblioteca padrão (sem dependências externas)
python -m unittest discover -s tests -v
```

---

## Documentação Adicional

- [Arquitetura e Módulos](docs/arquitetura.md)
- [Metodologia Experimental e Limitações](docs/metodologia-experimental.md)
- [Estudo Comparativo das Estratégias Híbridas](docs/estudo-hibridizacao.md)
- [Análise da Implementação Legada](docs/analise-legado.md)
