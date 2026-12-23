# Interface Web — ACO-PSO Lab (Pyodide / WebAssembly)

Aplicação web estática que executa os módulos Python reais de `src/aco_pso/` diretamente no navegador utilizando **Pyodide** dentro de um **Web Worker**.

## Estrutura

- `index.html`: aplicação SPA com 7 seções (`Início`, `Configurar`, `Acompanhamento`, `Resultados`, `Gráficos`, `Histórico`, `Guia Educativo`).
- `css/styles.css`: layout responsivo.
- `js/worker.js`: Web Worker que inicializa o Pyodide, carrega `py/aco_pso_pkg.json` no sistema de arquivos virtual e executa `InteractiveExperimentSession` passo a passo (com pausa, retomada e interrupção).
- `js/charts.js`: renderização Canvas 2D de rotas TSP, convergência (média ± desvio), boxplots e custo computacional, com exportação em PNG.
- `js/app.js`: controle da interface, validação, histórico em `localStorage`, comparação lado a lado e exportação CSV/JSON.
- `py/aco_pso_pkg.json`: bundle dos módulos Python puros gerado por `python scripts/build_web_bundle.py`.

## Execução local

```bash
python scripts/build_web_bundle.py
python -m http.server 8000 --directory web
```

Abra `http://localhost:8000` no navegador.
