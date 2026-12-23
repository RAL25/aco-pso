# Benchmarks

Este diretório contém as instâncias TSP padronizadas e o script de comparação científica entre as estratégias ACO e híbridas ACO-PSO (Etapa 11):

- `instances/`: instâncias TSP reproduzíveis (`tsp_10_ref.json`, `tsp_20_ref.json`, `tsp_30_ref.json`).
- `run_hybrid_comparison.py`: script reproduzível que executa `all_strategies` (`aco`, `aco_pso`, `dynamic_hybrid`, `cooperative_hybrid`) com sementes pareadas e aplica os testes de Wilcoxon e Friedman.
- `reference_results.json`: resultados experimentais consolidados de referência.

## Como executar

```bash
python benchmarks/run_hybrid_comparison.py
```
