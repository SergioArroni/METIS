# Calibrar

La calibración mide, una vez por tabla real, las dos anclas de cada métrica de fidelidad y de privacidad. También decide si la variable objetivo tiene señal para la utilidad. El método está en [Calibración](../concepts/calibration.md). Esta página explica cómo ejecutarla.

## Cómo ejecutarla

```bash
metis calibrate --config config.yaml
metis calibrate --config config.yaml --iterations 20     # sustituye n_iterations
```

`python -m metis.calibrate --config config.yaml` hace lo mismo. La orden:

1. lee `data.real` con su separador, quita las columnas `id` y no convierte tipos;
2. ejecuta `n_iterations` iteraciones de las referencias superior e inferior para las métricas de `metrics` (solo fidelidad y privacidad);
3. sondea la señal de utilidad cuando hay un `data.target`;
4. guarda las cotas en caché como JSON e imprime un resumen, con una línea por métrica que da sus anclas y `ok` o el motivo por el que se excluyó.

`data.synthetic` debe estar en el archivo, pero puede valer `"None"`. La tabla sintética no se usa.

## Configuración

```yaml
calibration:
  n_iterations: 10          # iteraciones por referencia (10 por defecto)
  sample_percentage: 100.0  # proporción de la tabla real con la que se dimensionan las partes (100 por defecto)
  base_seed: 42             # por defecto: reproducibility.seed y, si no existe, 42
  n_jobs: 1
  force: false              # true: ignora la caché y recalibra
  cache_dir: "metis/calibrate/cache"
  # bounds_file: "path/to/bounds.json"   # carga estas cotas y no consulta la caché
  # enabled: false                       # evalúa sin calibración
```

| Clave | Por defecto | Efecto |
|---|---|---|
| `n_iterations` | 10 | Iteraciones por referencia. Con más iteraciones, la media y la dispersión de cada referencia se estiman de forma más estable, con un coste lineal. |
| `sample_percentage` | 100.0 | Limita el tamaño `m` de la parte no vista a `n · pct / 100` (también se limita a `0.2·n`) |
| `base_seed` | `reproducibility.seed` | Las particiones de la calibración usan `base_seed + 1000 + i` |
| `force` | `false` | Recalibra aunque exista una caché válida |
| `cache_dir` | `metis/calibrate/cache` | Dónde se guardan en caché las cotas |
| `bounds_file` | ninguno | Carga un archivo de cotas concreto. No se consulta la caché. |
| `enabled` | (activado si existe la sección) | `false` omite la calibración |
| `mode` | ninguno | `default` también omite la calibración |

## Cuándo calibra `evaluate`

`metis evaluate` calibra por su cuenta cuando la configuración tiene una sección `calibration` no vacía. Primero busca un archivo válido en la caché y solo calcula cotas nuevas si no coincide ninguno. Ejecutar antes `metis calibrate` permite ver las anclas, y las exclusiones, antes de evaluar.

La caché se invalida cuando cambia:

- la tabla real;
- la lista de métricas, `schema`, `task_type`, `target`, `evaluation.metric_params`, `evaluation.ml_efficiency_config`, `aggregation.weights`, `aggregation.risk_aversion` o la partición;
- `n_iterations`, el tamaño de la muestra o la semilla base.

## Desde Python

`Evaluator.evaluate` no puede encontrar la caché porque no tiene la ruta de la configuración. Indícale el archivo:

```python
config["calibration"] = {"bounds_file": "metis/calibrate/cache/bounds_<dataset>_calibration_<key>_<YYYYMMDD>.json"}
summary = Evaluator().evaluate(real, synth, config, holdout=holdout)
```

O usa directamente el calibrador:

```python
from metis.calibrate import CalibrationBounds

bounds = CalibrationBounds.load("path/to/bounds.json")
bounds.get_bounds("fidelity.ks")          # (inferior, superior)
bounds.is_calibratable("privacy.dcr")     # False si está excluida
bounds.exclusion_reason("privacy.dcr")
print(bounds.get_summary())
```

## Cómo leer el resumen

```text
FIDELITY:
  fidelity.ks: [<lower> ± <sd>, <upper> ± <sd>] ok
  fidelity.kl: [...] excluded: range < 5×noise (range ..., noise ...)
PRIVACY:
  privacy.mia: [...] ok
UTILITY SIGNAL: applicable (TTR gain ..., threshold ..., 20 half-samples)
```

| Motivo | Qué significa | Qué hacer |
|---|---|---|
| `range < 5×noise` | Con este tamaño, la métrica no distingue el ruido o una copia de los datos reales | Acepta la exclusión o calibra sobre una tabla real mayor |
| `upper reference not above the lower one` | La métrica no separa las referencias en esta tabla | Nada: queda apartada |
| `a reference has no finite value` | La métrica no se aplicó en las referencias, por ejemplo porque no hay ninguna columna de su tipo | Nada |
| `UTILITY SIGNAL: not applicable` | Con este tamaño, las variables no predicen la variable objetivo por encima del ruido de muestreo | La utilidad es `not_applicable` en esta tabla |

!!! tip "Tamaño"
    Las anclas se miden sobre partes de `m` filas (el 20 % de la tabla real por defecto). Evalúa tablas sintéticas de un tamaño parecido. Si las tablas comparadas superan 1,25 × `m`, la ejecución avisa de que las notas calibradas son optimistas.
