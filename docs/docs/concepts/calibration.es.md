# Calibración

Un valor armonizado dice dónde queda una métrica en su propia escala absoluta. No dice si ese valor es bueno *para esta tabla*. En una tabla pequeña o ruidosa, incluso otra muestra real saca bastante menos de 1. La **calibración** fija el 0 y el 1 de cada métrica de fidelidad y de privacidad con dos referencias empíricas medidas sobre la tabla real:

- **1**: lo que sacarían filas reales que el generador nunca vio;
- **0**: lo que sacaría una tabla sin ningún valor (ruido para la fidelidad, una copia para la privacidad).

La calibración es **solo por métrica**, nunca por categoría ni por dimensión. El código está en `metis/calibrate/core/bounds.py` y `metis/shared/anchors.py`.

## Referencias

Cada una de las `n_iterations` iteraciones (10 por defecto) divide la tabla real en tres partes disjuntas: **entrenamiento / *holdout* / no vista**. Todas las evaluaciones de la iteración usan las mismas partes:

| Dimensión | Referencia superior (→ 1) | Referencia inferior (→ 0) |
|---|---|---|
| Fidelidad | La parte real no vista evaluada frente a la parte de entrenamiento | Ruido uniforme evaluado frente a la parte de entrenamiento |
| Privacidad | La parte real no vista evaluada frente a la parte de entrenamiento | Una copia exacta de filas de entrenamiento evaluada frente a la parte de entrenamiento |
| Utilidad | no se calibra | no se calibra |

Las dos referencias se miden **con el holdout dado**, exactamente igual que se evalúa una tabla sintética. Sin holdout, tanto la copia como el ruido parecen privados y los límites salen invertidos.

**Partición.** Las fracciones por defecto son 60/20/20. Las partes tienen `3m`, `m` y `m` filas, con `m = min(sample_size, 0.2·n)` y `sample_size = n · sample_percentage / 100`. Cada referencia se evalúa con tamaño `m`, el tamaño con el que el benchmark evalúa sus tablas sintéticas. En las tareas de clasificación, la partición se estratifica por el objetivo cuando cada clase tiene al menos tres filas. Es la misma función de partición que usa el benchmark (`metis/shared/splits.py`). Las semillas de calibración son `base_seed + 1000 + i`, así que una partición de calibración nunca coincide con una semilla de evaluación.

## Anclas

Para una métrica con iteraciones inferiores `L` e iteraciones superiores `U`:

```text
lower anchor l = mean(L) + z·sd(L)
upper anchor u = mean(U) − z·sd(U)          z = 1.645 (unilateral al 95 %)
calibrated     = clip((s − l) / (u − l), 0, 1)
```

Las anclas se sitúan en el cuantil unilateral del 95 % de cada referencia, hacia la otra. Si estuvieran en las medias, una muestra real independiente sacaría menos de 1 la mitad de las veces, y el recorte bajaría su media por debajo de 1. Con anclas en los cuantiles, una tabla que no se distingue de una muestra real no vista saca 1, y una que no se distingue del ruido (o de una copia) saca 0.

## Exclusión

Una métrica cuyas referencias no se distinguen entre sí se **excluye** en lugar de amplificar el ruido:

```text
noise = sqrt(sd(L)² + sd(U)²)
excluded if  mean(U) − mean(L) < NOISE_MULTIPLE · noise      (NOISE_MULTIPLE = 5)
```

Una métrica también se excluye cuando la referencia superior no está por encima de la inferior o cuando una referencia no tiene ningún valor finito. Una métrica excluida se aparta como `not_applicable`. Aparece con su motivo en el agregado `calibration_excluded` y no entra en ninguna nota.

## La utilidad no se calibra

La utilidad ya tiene una escala absoluta. 0 es un modelo sin señal y 1 es un modelo tan bueno como uno entrenado con otra muestra real (consulta [Armonización](harmonization.md#utility)). Aun así, la calibración hace una cosa por la utilidad: decide **una vez por tabla real** si el objetivo lleva una señal medible a su tamaño. Lo mide con 4 particiones × 5 semimuestras y guarda la decisión (`utility_signal`) junto con los límites. Toda evaluación que use esos límites sigue esa decisión, en lugar de decidir de nuevo con sus propias cinco semimuestras, que cambian de lado cerca del umbral.

## Aviso por métrica { #per-metric-warning }

Las medias pueden ocultar un defecto que solo ve una métrica. Tras la calibración, METIS compara cada métrica calibrada con su referencia superior:

```text
z = (mean(U) − s) / max(sd(U), WARNING_SD_FLOOR)      WARNING_SD_FLOOR = 0.005
```

Si `z ≥ WARNING_Z = 5`, la métrica aparece en `aggregates["calibration_warnings"]` como `{metric_id: z}`, ordenada de peor a mejor. `metis evaluate` imprime:

```text
Warning: <metric id> is <z> sd below another real sample
```

El aviso significa que la métrica es peor de lo que explica el ruido del muestreo real. **No cambia ninguna nota**. El suelo de la desviación típica evita que una métrica cuyas muestras reales apenas se mueven avise por redondeo.

## Aviso de tamaño

Las anclas se miden sobre partes de tamaño `m`, y los valores de las métricas mejoran con el número de filas. Si las tablas evaluadas tienen más de `1.25 · m` filas, la ejecución añade un aviso: las notas calibradas son optimistas. En ese caso, evalúa tablas del tamaño de la calibración, como hace el benchmark, o lee las `<dimension>_score_raw` sin calibrar.

## Caché

Los límites se guardan en caché como JSON en `calibration.cache_dir` (por defecto `metis/calibrate/cache`, relativo al directorio de trabajo). El archivo se llama `bounds_<dataset>_calibration_<data>_<config>_<params>_<YYYYMMDD>.json`. Un archivo en caché solo se reutiliza si coincide todo esto:

- **Datos**: una huella de la tabla real.
- **Configuración**: la lista de métricas, `task_type`, `schema`, la correspondencia de armonización y, cuando están definidos, `target`, `evaluation.metric_params`, `evaluation.ml_efficiency_config`, `aggregation.weights`, `aggregation.risk_aversion` y la partición.
- **Parámetros**: `n_iterations`, el tamaño de muestra y `base_seed`.

`calibration.force: true` recalibra sin mirar la caché. `calibration.bounds_file` carga un archivo concreto y se salta la búsqueda.

!!! note "Formato del archivo de límites"
    METIS 2.0 escribe el formato 3 (anclas por métrica en los cuantiles). Los archivos de formato 2 se reconstruyen al cargarlos a partir de las iteraciones que guardan. Los archivos con la antigua organización por familia se rechazan, así que vuelve a ejecutar la calibración.

## Cambiar la partición

Si tus tablas evaluadas no se partieron 60/20/20, fija las fracciones para que las referencias se construyan igual:

```yaml
benchmark:
  split: [0.34, 0.33, 0.33]
```

`benchmark.split` y `calibration.split` son la misma decisión. Cada lado lee su propia clave y, si falta, recurre a la otra.

!!! warning "Aviso"
    `calibration.split` se lee, pero no está en la lista de claves conocidas, así que provoca un `UnknownConfigKeyWarning`. `benchmark.split` fija las dos sin aviso.
