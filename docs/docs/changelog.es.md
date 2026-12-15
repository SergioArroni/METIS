# Cambios

Aquí se documentan todos los cambios relevantes de METIS.

## [2.0.0] — 2026-12-14

METIS 2.0 cambia cómo se tipan las columnas, cómo se calibran las métricas y cómo se agregan las notas. Las configuraciones y los ficheros de calibración de 1.x tienen que actualizarse. Consulta [Migración](#migrating-from-1x) más abajo.

### Empaquetado

- Requiere **Python ≥ 3.14**.
- Publicado en PyPI como **`metis-val`**, con los extras `ml`, `dev`, `docs` y `all`.
- Los generadores del benchmark funcionan sobre SDV 2, pgmpy, smartnoise-synth y torch. pandas se queda por debajo de 3 por SDV y smartnoise.

### Tipos y esquema

- **Cinco tipos de columna**: `nominal`, `ordinal` (con `levels` obligatorio), `continuous` (con `datetime: true` opcional, en segundos), `discrete` (`levels` o `step`) e `id`.
- Los tipos de 1.x `categorical`, `boolean`, `text`, `code_numeric`, `datetime` y `geospatial`, y la clave `ranges`, ahora **lanzan un error** que indica el sustituto.
- Los ordinales se leen de dos maneras, por nivel para las frecuencias y por rango para las distancias y el orden, y cada par de variables cuenta una sola vez por métrica.
- Los valores ausentes se conservan en lugar de descartar las filas incompletas. Los valores sintéticos ilegibles se tratan como ausentes y se cuentan.
- Nuevo **`metis infer-schema <csv> [--sep]`**, que propone un esquema con sus motivos como comentarios. `data.schema: auto` lo infiere al ejecutar.

### Taxonomía

- 47 métricas en la taxonomía (fidelidad 32, utilidad 6, privacidad 9). Las categorías se dividen en subcategorías de métricas que miden lo mismo; `utility.probabilistic` y `privacy.mechanism_based` contienen directamente una sola métrica.
- Fidelidad: `global` (`distances`, `detection`), `marginal` (`tails`, `scales`, `coverage`), `conditional` (`num_num`, `num_cat`, `cat_cat`). `correlation_matrix` pasa a `num_num` y `outliers_coverage` a `tails`.
- Nueva `fidelity.discriminator`: una prueba de dos muestras con un clasificador (CatBoost, ROC AUC).
- Utilidad: `ml_efficiency` (`standalone`, `aggregate`) y `probabilistic`. La nueva `utility.log_loss` puntúa TSTR por log-loss.
- Privacidad: los tres ataques (`mia`, `inference_attack`, `record_linkage`) forman una subcategoría, `attacks`. `syntactic` y `empirical_similarity` son las otras subcategorías basadas en el dataset.

### Métricas

- Los ataques de privacidad se auditan en la cola: una cota inferior de ε frente al *holdout*, con nota `e^(−ε̂)`. k-anonimato, l-diversidad y t-proximidad se evalúan como ataques relativos al holdout. DCR y NNAA comparan filas de entrenamiento con filas del holdout. **Sin holdout, las métricas de privacidad basadas en el dataset no se aplican.** El SDK emite un `MissingHoldoutWarning`.
- `privacy.differential_privacy` ya no supone un ε por defecto.
- La utilidad usa una escala absoluta y simétrica entre un modelo sin variables (0) y otra muestra real (1). El modelo es CatBoost con sus valores por defecto y parada temprana, sin búsqueda de hiperparámetros. La métrica de clasificación es la ROC AUC macro. La utilidad es `not_applicable` cuando el target no tiene señal medible.
- Cada resultado de métrica tiene un `status`: `ok`, `not_applicable` o `error`. Las métricas que no se aplicaron o fallaron nunca entran en una nota como 0.

### Calibración

- La calibración es **por métrica**, nunca por dimensión. Cada métrica de fidelidad y privacidad obtiene sus propias anclas a partir de `n` iteraciones que dividen la tabla real en train / holdout / unseen (60/20/20, estratificada por el target):
    - fidelidad: referencia superior la parte unseen, referencia inferior ruido uniforme;
    - privacidad: referencia superior la parte unseen, referencia inferior una copia exacta de la parte train;
    - ambas se miden con el holdout.
- Las anclas se sitúan en el cuantil unilateral del 95 % de cada referencia. Una métrica cuyo rango queda por debajo de 5 × su ruido se excluye con su motivo.
- La utilidad no se calibra. La calibración decide una vez por tabla si el target tiene señal y guarda esa decisión con las cotas.
- Nuevo **aviso por métrica** (`calibration_warnings`): una métrica más de 5 desviaciones típicas por debajo de otra muestra real se lista sin cambiar la nota. `metis evaluate` lo imprime.
- Se avisa cuando las tablas evaluadas son más grandes que las partes de calibración.
- Formato 3 del fichero de cotas. Los ficheros de formato 2 se reconstruyen al cargarlos, y los ficheros por familias de 1.x se rechazan.

### Agregación

- **Operadores fijos**: la media de métricas a subcategoría y de subcategorías a categoría, y `ssd` (equivalente cierto exponencial, λ = 3) de categorías a dimensión y de dimensiones a nota compuesta. `calibration.tune_aggregators` se ignora.
- Aversión al riesgo por defecto λ = 3 (`aggregation.risk_aversion`).
- `aggregation.weights` acepta cualquier nodo de la taxonomía, relativo a sus hermanos.
- Cada dimensión lista sus métricas `not_applicable` y fallidas y se marca como incompleta.

### Reglas de dominio

- Nuevo eje transversal, `data.constraints`. Las reglas salen del esquema (niveles, rejilla) y de las reglas del usuario: `range`, `allowed`, `grid`, `compare`, `linear`, `derived`, `present`, `absent` y `conditional`. Cada una se informa como proporción de incumplimientos con un intervalo de Wilson al 95 %, y también se comprueba sobre la tabla real. Estas reglas nunca entran en una nota.

### Benchmark

- Doce generadores registrados (más el alias `bayesian_network` de `bn`). La partición es la misma que la de la calibración. Cada generador produce tantas filas como la parte unseen, y `real_data` devuelve las filas unseen.
- `adsgan` ya no está registrado: antes entrenaba CTGAN con ese nombre.

### Migración desde 1.x { #migrating-from-1x }

| 1.x | METIS 2.0 |
|---|---|
| `categorical`, `boolean`, `text`, `code_numeric` | `nominal` |
| `datetime` | `continuous` con `datetime: true` |
| `geospatial` | `continuous` |
| `discrete` con `ranges` | `discrete` con `levels` o `step` |
| Ficheros de calibración por familias | Recalibrar (`metis calibrate`) |
| `calibration.tune_aggregators` | Quitarlo (se ignora) |
| Privacidad sin holdout | Añadir `data.holdout` / `holdout=` |

## [0.1.0] — 2026-05-26

### Añadido

- Primera versión pública
- 48 métricas repartidas entre fidelidad (26), utilidad (5) y privacidad (9)
- Calibración con cotas empíricas y caché
- Agregación por dominancia estocástica
- Modo benchmark con pruebas estadísticas de Friedman-Nemenyi
- 13 generadores (7 de referencia + 6 del estado del arte)
- CLI con los comandos `evaluate`, `calibrate` y `version`
- SDK de Python con la clase `Evaluator` y `evaluate_from_config()`
- Configuración mediante YAML
- Generación de informes en JSON y Markdown
- Evaluación en varias ejecuciones con estadísticas entre ejecuciones
- Integración con SonarCloud para la calidad del código
- Sitio de documentación con MkDocs
- Publicación en PyPI como `metis-val`
