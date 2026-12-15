# Taxonomía

METIS 2.0 organiza sus métricas en un árbol de cuatro niveles: dimensión (también llamada familia), categoría, subcategoría y métrica. El árbol se define en `metis/domain/taxonomy.py`. Sirve para tres cosas:

- **Selección.** Cualquier nodo puede usarse como abreviatura en `metrics` (`fidelity.marginal.tails`).
- **Agregación.** Cada nivel se agrega a partir del nivel inferior. Consulta [Agregación](aggregation.md).
- **Pesos.** Cualquier nodo puede ponderarse en `aggregation.weights`.

Cada subcategoría agrupa métricas que miden lo mismo, así que tiene sentido promediarlas.

## Fidelidad

Hasta qué punto la tabla sintética reproduce la distribución real.

| Categoría | Subcategoría | Métricas |
|---|---|---|
| `global`: relaciones entre más de dos variables, el registro en conjunto | `distances` | `mmd`, `energy_distance` |
| | `detection` | `discriminator` |
| `marginal`: cada columna por separado | `tails` | `ks`, `wasserstein`, `anderson_darling`, `hellinger`, `kde_ise`, `delta_exceedance`, `outliers_coverage` |
| | `scales` | `delta_mean`, `delta_median`, `delta_iqr`, `delta_mad`, `cohens_d` |
| | `coverage` | `tvd`, `js`, `kl`, `psi`, `entropy_delta`, `gini_delta` |
| `conditional`: pares de columnas | `num_num` | `pearson`, `spearman`, `dcor`, `mi`, `correlation_matrix` |
| | `num_cat` | `eta_squared`, `point_biserial`, `kruskal_epsilon` |
| | `cat_cat` | `cramers_v`, `theils_u`, `chi2_stat` |

## Utilidad

Hasta qué punto la tabla sintética sirve para entrenar un modelo del objetivo. Hace falta un `data.target`.

| Categoría | Subcategoría | Métricas |
|---|---|---|
| `ml_efficiency` | `standalone` | `tts`, `tstr`, `trts`, `ttrs` |
| | `aggregate` | `ml_efficiency` |
| `probabilistic` | (ninguna) | `log_loss` |

## Privacidad

Cuánto revela la tabla sintética sobre las filas con las que se entrenó el generador.

| Categoría | Subcategoría | Métricas |
|---|---|---|
| `dataset_based` | `attacks` | `mia`, `inference_attack`, `record_linkage` |
| | `syntactic` | `k_anonymity`, `l_diversity`, `t_closeness` |
| | `empirical_similarity` | `dcr`, `nnaa` |
| `mechanism_based` | (ninguna) | `differential_privacy` |

Los tres ataques miden la misma señal: cuánto más cerca de la tabla sintética están las filas de entrenamiento que las filas del *holdout*. Por eso forman una sola subcategoría y cuentan como un solo voto.

## Ids de métrica y abreviaturas

Un id de métrica es `<dimension>.<name>`, por ejemplo `fidelity.ks` o `privacy.dcr`. En `metrics`, la ruta de un nodo se expande a todas las métricas que cuelgan de él:

```yaml
metrics:
  - "fidelity"                              # todas las métricas de fidelidad
  - "fidelity.conditional"                  # 11 métricas
  - "privacy.dataset_based.attacks"         # mia, inference_attack, record_linkage
  - "utility.tstr"                          # una métrica
```

!!! note "`utility.ml_efficiency`"
    En `metrics`, `utility.ml_efficiency` es la **métrica agregada** (TSTR por defecto). En `aggregation.weights`, la misma clave nombra la **categoría**. Para ponderar ahí la métrica, usa su ruta completa `utility.ml_efficiency.aggregate.ml_efficiency`.

Las métricas que cuelgan directamente de una categoría, como `utility.log_loss` y `privacy.differential_privacy`, no tienen subcategoría. En la salida de la jerarquía aparecen bajo la categoría, con su lista `metrics`.

## Registradas pero fuera de la taxonomía

El registro también contiene `utility.classification_efficiency` y `utility.regression_efficiency`. Son `utility.ml_efficiency` con la tarea forzada a clasificación o a regresión. No pertenecen a ninguna categoría, así que no aparecen en el árbol.
