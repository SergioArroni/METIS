# Métricas

Todas las métricas de METIS 2.0, agrupadas como en la [taxonomía](../concepts/taxonomy.md). Son 47: 32 de fidelidad, 6 de utilidad y 9 de privacidad. Todos los valores están armonizados a [0, 1], con 1 como mejor valor (consulta [Armonización](../concepts/harmonization.md)). Los argumentos del constructor van en `evaluation.metric_params`.

Las definiciones exactas, donde METIS se aparta de la fórmula habitual, están en el [PDF de definiciones de las métricas](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions_es.pdf) ([inglés](https://github.com/SergioArroni/METIS/blob/main/docs/metric-definitions/metric_definitions.pdf)).

**Columnas** indica qué vista lee la métrica:

- **num**: `continuous`, `discrete`, el rango de una `ordinal` y las fechas en segundos;
- **cat**: `nominal` y el nivel de una `ordinal`;
- **all**: ambas.

## Fidelidad

### `fidelity.global`: el registro en su conjunto

| Id | Subcategoría | Qué mide | Columnas | Parámetros |
|---|---|---|---|---|
| `fidelity.mmd` | distances | Discrepancia media máxima con un núcleo, estimador insesgado | num | `kernel` (`rbf`), `gamma`, `max_samples` (2000) |
| `fidelity.energy_distance` | distances | Coeficiente de energía `E(P,Q) / (2·E‖X−Y‖)`, 0 si y solo si las distribuciones son iguales | num | `max_samples` (2000), `alpha` (1.0) |
| `fidelity.discriminator` | detection | Test de dos muestras con un clasificador: CatBoost separa las filas reales de las sintéticas, ROC AUC con 3 particiones, nota `2·(1 − AUC)` | all | `max_samples` (5000) |

### `fidelity.marginal`: cada columna

| Id | Subcategoría | Qué mide | Columnas | Parámetros |
|---|---|---|---|---|
| `fidelity.ks` | tails | Estadístico de Kolmogorov–Smirnov | num | ninguno |
| `fidelity.wasserstein` | tails | Distancia del transportista (earth mover's distance) dividida por la desviación típica real | num | ninguno |
| `fidelity.anderson_darling` | tails | Discrepancia de Anderson–Darling con corrección de sesgo, dividida por su máximo (pondera las colas) | num | ninguno |
| `fidelity.hellinger` | tails | Distancia de Hellinger sobre los intervalos por cuantiles de la columna real | num | `n_bins` (10) |
| `fidelity.kde_ise` | tails | Error cuadrático integrado entre las KDE de las densidades estandarizadas | num | ninguno |
| `fidelity.delta_exceedance` | tails | Diferencia en las probabilidades de excedencia en los percentiles reales 1/5/10 y 90/95/99 | num | ninguno |
| `fidelity.outliers_coverage` | tails | Cobertura del rango, de los valores atípicos y de la densidad, combinadas | num | `outlier_method` (`iqr`), `iqr_factor` (1.5), `zscore_threshold` (3.0) |
| `fidelity.delta_mean` | scales | `abs(mean_r − mean_s) / sd_r` | num | ninguno |
| `fidelity.delta_median` | scales | `abs(median_r − median_s) / IQR_r` | num | ninguno |
| `fidelity.delta_iqr` | scales | Diferencia relativa del IQR | num | ninguno |
| `fidelity.delta_mad` | scales | Diferencia relativa de la mediana de las desviaciones absolutas | num | ninguno |
| `fidelity.cohens_d` | scales | Diferencia de medias estandarizada con desviación típica combinada | num | ninguno |
| `fidelity.tvd` | coverage | Distancia de variación total (las columnas continuas, sobre intervalos por cuantiles reales) | all | `n_bins` (10) |
| `fidelity.js` | coverage | Distancia de Jensen–Shannon | all | `n_bins` (10) |
| `fidelity.kl` | coverage | Divergencia de Kullback–Leibler KL(real ‖ sintética), recortada en 10 | all | ninguno |
| `fidelity.psi` | coverage | Índice de estabilidad poblacional sobre los deciles reales, recortado en 10 | all | ninguno |
| `fidelity.entropy_delta` | coverage | Diferencia relativa de la entropía de Shannon | all | `n_bins` (50) |
| `fidelity.gini_delta` | coverage | Diferencia del coeficiente de Gini | num | ninguno |

### `fidelity.conditional`: pares de columnas

Cada par aporta `abs(association_real − association_synthetic)`. La métrica es la media sobre los pares.

| Id | Subcategoría | Asociación | Parámetros |
|---|---|---|---|
| `fidelity.pearson` | num_num | Correlación de Pearson | ninguno |
| `fidelity.spearman` | num_num | Correlación de rangos de Spearman | ninguno |
| `fidelity.dcor` | num_num | Correlación de distancias con corrección de sesgo | ninguno |
| `fidelity.mi` | num_num | Información mutua | `bins` (10) |
| `fidelity.correlation_matrix` | num_num | Semejanza de la matriz de correlaciones completa (Frobenius, espectral, RV) | `method` (`combined`), `rv_alpha` (0.05) |
| `fidelity.eta_squared` | num_cat | η² (varianza explicada por la categoría) | ninguno |
| `fidelity.point_biserial` | num_cat | Correlación biserial puntual (solo columnas categóricas binarias) | ninguno |
| `fidelity.kruskal_epsilon` | num_cat | ε² de Kruskal–Wallis | ninguno |
| `fidelity.cramers_v` | cat_cat | V de Cramér | ninguno |
| `fidelity.theils_u` | cat_cat | U de Theil, en los dos sentidos de cada par | ninguno |
| `fidelity.chi2_stat` | cat_cat | V de Cramér al cuadrado con corrección de sesgo | ninguno |

## Utilidad { #utility }

La utilidad necesita `data.target`. El modelo es **CatBoost con sus valores por defecto**, con parada temprana sobre una porción de validación de las filas de entrenamiento. No hay búsqueda de hiperparámetros. Las categóricas de hasta 10 niveles se codifican en one-hot. Cada estrategia se puntúa sobre `n_splits` particiones 80/20 repetidas (5 por defecto). Si se da un *holdout*, este es el conjunto de prueba de las estrategias que se prueban sobre datos reales.

La métrica de la tarea `m` es:

- el ROC AUC macro uno contra el resto, en clasificación;
- el MAE, en regresión;
- el kappa con pesos cuadráticos, para un objetivo ordinal.

Las notas están en la escala absoluta descrita en [Armonización](../concepts/harmonization.md#utility). 1 significa tan útil como otra muestra real del mismo tamaño, y 0, no mejor que ignorar las variables predictoras. Si la tabla real no tiene una señal medible con su tamaño, la utilidad es `not_applicable`.

| Id | Categoría / subcategoría | Entrenamiento → prueba | Qué indica |
|---|---|---|---|
| `utility.tstr` | ml_efficiency / standalone | sintética → real | ¿Puede la tabla sintética **sustituir** a los datos reales de entrenamiento? |
| `utility.tts` | ml_efficiency / standalone | sintética → sintética | Cuánto se puede aprender de la tabla sintética por sí sola |
| `utility.trts` | ml_efficiency / standalone | real → sintética | Si las filas sintéticas siguen la relación real |
| `utility.ttrs` | ml_efficiency / standalone | real + sintética → real | Valor como aumento de datos (una tabla sintética inútil aún obtiene una nota cercana a TTR) |
| `utility.ml_efficiency` | ml_efficiency / aggregate | — | Media de las estrategias seleccionadas, **solo TSTR** por defecto |
| `utility.log_loss` | probabilistic | sintética → real | TSTR puntuado con log-loss: ¿está el modelo *seguro* de las etiquetas correctas? Solo objetivos únicos nominales o binarios. |

La referencia es siempre TTR (real → real), que se calcula una vez y comparten todas las estrategias. Las opciones de utilidad van en `evaluation.ml_efficiency_config`:

| Clave | Por defecto | Significado |
|---|---|---|
| `strategies` | `[tstr]` | Estrategias que promedia `utility.ml_efficiency` (`tstr`, `tts`, `trts`, `ttrs`) |
| `n_splits` | 5 | Particiones de entrenamiento/prueba por estrategia |
| `n_runs` | 1 | Modelos por partición |
| `thread_count` | valor por defecto de CatBoost | Hilos de CatBoost (`-1` o ≥ 1) |
| `cache_ttr` | `true` | Guarda los ajustes de TTR en una caché de todo el proceso, que reutilizan las evaluaciones posteriores contra la misma tabla real |

`n_trials` (la antigua búsqueda de hiperparámetros) se acepta y se ignora.

## Privacidad { #privacy }

Las notas de privacidad valen 1 para «no revela más que una muestra independiente» y 0 para «tan malo como una copia». Todas las métricas basadas en el conjunto de datos comparan las filas de entrenamiento (miembros) con el *holdout* (no miembros). **Sin holdout, estas ocho métricas son `not_applicable`.**

### `privacy.dataset_based.attacks`

Cada ataque se audita en la cola. ε̂ es la cota inferior de confianza al 95 % de `max_t log(TPR(t) / FPR(t))`, con los umbrales fijados sobre el holdout, y la nota es `e^(−ε̂)`. Unos pocos registros memorizados bajan la nota aunque el AUC del caso medio apenas se mueva.

| Id | Ataque | Parámetros |
|---|---|---|
| `privacy.mia` | Inferencia de pertenencia: cuánto más cerca está un registro de la tabla sintética que de los demás registros reales | `max_records` (5000), `min_records` (10) |
| `privacy.inference_attack` | Inferencia de atributos: adivinar un valor sensible a partir del registro sintético más cercano en las demás columnas | `sensitive_columns` (por defecto, el objetivo), `n_bins` (5) |
| `privacy.record_linkage` | Enlace sobre los cuasi-identificadores: ¿coincide un registro sintético con un registro de entrenamiento de forma inusualmente buena? | `linking_columns` (por defecto, todas salvo el objetivo), `reference_quantile` (0.5), `distance_threshold` |

### `privacy.dataset_based.syntactic`

k-anonimato, l-diversidad y t-proximidad evaluados **como ataques a la tabla sintética publicada**, en relación con el holdout. La nota es `1 − max(0, (rate − baseline) / (1 − baseline))`. Los cuasi-identificadores numéricos se generalizan en `n_bins` intervalos por cuantiles. El objetivo nunca es un cuasi-identificador.

| Id | El ataque tiene éxito cuando la clase sintética de la víctima… | Parámetros |
|---|---|---|
| `privacy.k_anonymity` | tiene menos de `target_k` registros | `quasi_identifiers`, `target_k` (5), `n_bins` (5) |
| `privacy.l_diversity` | tiene menos de `target_l` valores sensibles y su moda es el valor de la víctima | `quasi_identifiers`, `sensitive_columns` (por defecto, el objetivo), `target_l` (3), `n_bins` (5) |
| `privacy.t_closeness` | está más lejos que `threshold_t` (EMD) de la distribución sensible global, en dirección al valor de la víctima | `quasi_identifiers`, `sensitive_column(s)` (por defecto, el objetivo), `threshold_t` (0.2), `n_bins` (5) |

### `privacy.dataset_based.empirical_similarity`

Visiones de la cercanía en el caso medio:

| Id | Nota | Parámetros |
|---|---|---|
| `privacy.dcr` | Para cada registro sintético, ¿su registro real más cercano es de entrenamiento o del holdout? Riesgo = proporción por encima de la esperada sin memorización. Nota = `1 − risk`. | `columns` |
| `privacy.nnaa` | Exactitud adversaria del vecino más cercano frente al holdout menos la obtenida frente a las filas de entrenamiento. Nota = `1 − clip(loss / 0.5, 0, 1)`. | `exclude_self` (`true`) |

Las distancias usan una codificación común para tipos mixtos:

- las columnas numéricas se tipifican (z-score) sobre los datos reales, con indicadores de valores ausentes;
- las categóricas se codifican en one-hot y se ponderan para que una discrepancia cueste 1;
- las ordinales usan la distancia de rangos de Gower.

### `privacy.mechanism_based`

| Id | Nota | Parámetros |
|---|---|---|
| `privacy.differential_privacy` | `exp(−ε/2)` del presupuesto declarado, que se da por bueno y no se verifica. 0 cuando δ ≥ 1/n. NaN con un error cuando no se configura ningún ε y el generador no declara ninguno. | `epsilon`, `delta`, `verify_empirically` |

## Fuera de la taxonomía

También están registradas `utility.classification_efficiency` y `utility.regression_efficiency`. Son `utility.ml_efficiency` con la tarea forzada y no pertenecen a ninguna categoría.
