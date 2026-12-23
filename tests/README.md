# Suíte de Testes Automatizados

Testes organizados por módulo seguindo a Etapa 4 do plano de desenvolvimento:

- `conftest.py`: configuração de caminho para Pytest.
- `test_tsp.py`: geração de cidades, matriz simétrica, distâncias exatas, reprodutibilidade e validação de rotas.
- `test_aco.py`: feromônios (inicialização, evaporação, depósito), construção de rotas, probabilidades, critérios de parada e cancelamento.
- `test_pso.py`: inicialização, limites, velocidade/posição, `pbest`/`gbest`, estratégias de inércia/Clerc, cache discreto e estagnação.
- `test_hybrid.py`: avaliação de partículas via ACO, separação treino/validação e integração ACO-PSO.
- `test_strategies.py`: estratégias híbridas experimental dinâmica e cooperativa + modo `all_strategies` com Friedman.
- `test_evaluation_and_viz.py`: estatísticas descritivas, Wilcoxon, Friedman + pós-teste Holm, tamanho de efeito, custo computacional e geração de gráficos PNG.
- `test_experiments_and_storage.py`: serialização JSON de configurações, executor de experimentos, CSVs brutos/consolidados, índice e reprodução exata.
- `test_web_bridge.py`: ponte Pyodide em Python puro (`InteractiveExperimentSession` e exportação CSV).

## Execução

```bash
pytest -v
# ou sem dependências externas:
python -m unittest discover -s tests -v
```
