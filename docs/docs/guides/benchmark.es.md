# Benchmark de generadores

El benchmark entrena varios generadores sobre la misma tabla real, evalúa cada uno con METIS en varias semillas y los ordena con un contraste estadístico. Está en `metis.sota_models`. No hay subcomando de la CLI: ejecútalo desde Python.

Los generadores necesitan el extra `benchmark`:

```bash
pip install "metis-val[benchmark]"
```

## Cómo funciona una ejecución del benchmark

Para cada semilla (`reproducibility.seed`, `+1`, …, `n_runs` semillas):

1. **Partición.** La tabla real (solo las columnas del esquema, sin las columnas `id`) se parte en **entrenamiento / *holdout* / no vista**. Las fracciones por defecto son 60/20/20, estratificadas por la variable objetivo en clasificación. Todos los generadores de una semilla reciben la misma partición.
2. **Entrenamiento.** Cada generador se ajusta sobre la parte de entrenamiento con los tipos declarados: nominal, ordinal con sus niveles, continua y discreta. Las fechas se entrenan como segundos y después se vuelven a convertir en fechas.
3. **Generación.** Cada generador produce `len(unseen) × sample_ratio` filas. `real_data` devuelve las propias filas no vistas.
4. **Evaluación.** Cada tabla sintética se evalúa frente a la parte de entrenamiento, con el holdout. Es el mismo pipeline que `metis evaluate`.

Si la configuración tiene una sección `calibration`, las cotas se calculan (o se cargan de la caché) **una sola vez sobre toda la tabla real** antes del bucle, y todas las evaluaciones las usan. Las particiones propias de la calibración nunca reutilizan una semilla del benchmark.

## Configuración

El benchmark lee el mismo YAML que la evaluación más una sección `benchmark` (tomado de `metis/configs/config_cardio.yaml`):

```yaml
data:
  real: "data/real/cardio_train.csv"
  synthetic: "None"
  target: "cardio"
  task_type: "classification"
  schema: { ... }

metrics: [ ... ]

reproducibility:
  seed: 42

calibration:
  n_iterations: 10

benchmark:
  enabled: true
  output_dir: "metis/sota_models/results/benchmark_cardio"   # obligatorio
  n_runs: 5                     # semillas 42..46 (3 por defecto)
  sample_ratio: 1.0             # filas sintéticas por fila no vista (1.0 por defecto)
  persist_artifacts: true       # conserva los CSV sintéticos (true por defecto)
  # split: [0.6, 0.2, 0.2]      # entrenamiento / holdout / no vista
  generators:                   # obligatorio
    - name: "real_data"
      params: {}
    - name: "uniform_noise"
      params: {}
    - name: "bootstrap"
      params: {}
    - name: "smotenc"
      params: {k_neighbors: 5}
    - name: "delete_zero"
      params: {deletion_rate: 0.5}
    - name: "delete_mean"
      params: {deletion_rate: 0.5}
    - name: "gaussian_copula"
      params: {}
    - name: "bn"
      params: {max_parents: 3}
    - name: "cart"
      params: {max_depth: 10, min_samples_split: 10}
    - name: "ctgan"
      params: {epochs: 300, batch_size: 500}
    - name: "tvae"
      params: {epochs: 300, batch_size: 500}
    - name: "dpctgan"
      params: {epsilon: 1.0, epochs: 300, batch_size: 500, sigma: 1.0}
  statistical_test:
    method: "friedman-nemenyi"
    alpha: 0.05
```

## Cómo ejecutarlo

```python
from metis.sota_models import BenchmarkOrchestrator, BenchmarkReporter

orch = BenchmarkOrchestrator("metis/configs/config_cardio.yaml")
results = orch.run_benchmark()            # escribe <output_dir>/benchmark_results.json

scores = orch.get_aggregated_scores()     # una fila por generador: media y desviación típica por dimensión

BenchmarkReporter(results, "metis/sota_models/results/benchmark_cardio").generate_reports(
    statistical_test="friedman-nemenyi", alpha=0.05
)
```

!!! note "Nota"
    `run_benchmark` no escribe por sí solo los informes de comparación. Llama a `BenchmarkReporter.generate_reports` con el contraste y el α que quieras. La sección `benchmark.statistical_test` se lee en la configuración del benchmark, pero el emisor de informes recibe su método y su α como argumentos.

`benchmark.enabled: false` hace que `run_benchmark` lance un error, así que el mismo archivo puede conservar una sección de benchmark sin ejecutarla.

## Generadores

`GeneratorRegistry.available()` lista las claves registradas (`metis/sota_models/generators/registry.py`). Hay 12 generadores y un alias:

| Clave | Tipo | Parámetros (valores por defecto) |
|---|---|---|
| `real_data` | Referencia: filas de la parte real no vista | ninguno |
| `uniform_noise` | Línea base: ruido uniforme sobre cada columna | ninguno |
| `bootstrap` | Línea base: muestreo aleatorio de filas de entrenamiento | ninguno |
| `smotenc` | Línea base: interpolación SMOTE-NC | `k_neighbors` (5). `target_column` y `task_type` se rellenan a partir de `data`. |
| `delete_zero` | Línea base: borra valores e imputa cero | `deletion_rate` (0.1) |
| `delete_mean` | Línea base: borra valores e imputa la media | `deletion_rate` (0.1) |
| `gaussian_copula` | Línea base: cópula gaussiana (SDV) | ninguno |
| `bn` (alias `bayesian_network`) | Red bayesiana (pgmpy) | `max_parents` (3) |
| `cart` | Sintetizador CART secuencial, como en synthpop | `max_depth` (None), `min_samples_split` (10), `min_samples_leaf` (5) |
| `ctgan` | CTGAN (SDV) | `epochs` (300), `batch_size` (500) |
| `tvae` | TVAE (SDV) | `epochs` (300), `batch_size` (500) |
| `dpctgan` | DP-CTGAN (smartnoise-synth) | `epsilon` (1.0), `epochs` (300), `batch_size` (500), `sigma` (1.0) |

Todo generador recibe además `random_state` = la semilla.

!!! warning "ADS-GAN"
    `ADSGANGenerator` se exporta, pero **no está registrado**, y al construirlo se lanza `NotImplementedError`. Antes entrenaba CTGAN con ese nombre. Usa `ctgan` de forma explícita o registra una implementación real.

## Salidas

| Archivo | Lo escribe | Contenido |
|---|---|---|
| `benchmark_results.json` | `run_benchmark` | Cada generador × semilla: agregados, valores de las métricas y la ruta del CSV sintético |
| `synthetic_artifacts/<timestamp>/<dataset>/<generator>_seed<seed>.csv` | `run_benchmark` | Las tablas sintéticas cuando `persist_artifacts: true`. Si no, van a un directorio temporal que se borra al final. Las partes reales nunca se escriben. |
| `benchmark_comparison.md` | `BenchmarkReporter` | Resumen, clasificaciones y contrastes |
| `benchmark_comparison.json` | `BenchmarkReporter` | Lo mismo, en formato legible por máquina |
| `scores_raw.csv` | `BenchmarkReporter` | Nota por generador y semilla |
| `summary_statistics.csv` | `BenchmarkReporter` | Media y dispersión por generador |
| `rankings_<dimension>.csv` | `BenchmarkReporter` | Posición media por generador |

`metis.sota_models.comparison.reporter.compare_across_datasets` combina las salidas de varios benchmarks en `cross_dataset_comparison.json` y `cross_dataset_comparison.md`.

## Contrastes estadísticos

`get_statistical_test(name, alpha)` acepta:

- `friedman-nemenyi` (también `friedman`, `nemenyi`): una prueba de Friedman sobre los generadores, con la semilla como bloque, seguida de comparaciones post hoc de Nemenyi;
- `wilcoxon`: la prueba de rangos con signo de Wilcoxon, para comparar exactamente dos generadores.

## Añadir un generador

Consulta [Ampliar METIS](extending.md#add-a-generator).
