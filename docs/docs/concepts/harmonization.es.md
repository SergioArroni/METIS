# Armonización

Las métricas hablan idiomas distintos. KS es una distancia en [0, 1], Wasserstein está en las unidades de la columna, la V de Cramér es una asociación y un ataque produce un ε. La **armonización** lleva todas las métricas a una misma escala antes de cualquier otro paso:

> **[0, 1], donde 1 es el mejor valor.**

Un valor armonizado sigue siendo una lectura *absoluta*. Por sí solo no dice si 0,8 es bueno para esta tabla. Eso le corresponde a la [calibración](calibration.md), que reescala cada métrica de fidelidad y de privacidad entre dos anclas medidas sobre la tabla real.

```text
valor bruto ──► valor armonizado [0, 1] ──► valor calibrado [0, 1] ──► agregación
            (esta página)                  (fidelidad, privacidad)
```

## Fidelidad

Las métricas de fidelidad se calculan **por columna** (marginales), **por par** (condicionales) o **sobre la tabla entera** (globales).

1. **Valor bruto sin escala.** Las métricas que se miden en las unidades de la columna se hacen primero independientes de la escala. Wasserstein se divide por la desviación típica de la columna real y el error cuadrático integrado de la KDE se multiplica por ella. Los deltas de escala son relativos a una dispersión real: `delta_mean` usa la desviación típica real y `delta_median` el IQR real.
2. **Armonización.** Se aplica la función que corresponde al tipo de la métrica (tabla siguiente).
3. **Media.** El valor de la métrica es la media sobre las columnas o pares válidos. Una métrica sin ninguna columna aplicable queda como `not_applicable`. Una cuyas columnas han fallado todas es un error (NaN con `details["error"]`). Ninguno de los dos casos es nunca un 0 silencioso.

Las métricas condicionales comparan una asociación medida en las dos tablas. Cada par aporta el delta `|real − synthetic|`, que después se armoniza como una distancia.

| Tipo | Fórmula | Lo usan |
|---|---|---|
| Distancia acotada | `1 − x` | `ks`, `anderson_darling`, `hellinger`, `delta_exceedance`, `tvd`, `js`, `gini_delta`, `energy_distance` y los deltas por par de `pearson`, `spearman`, `dcor`, `eta_squared`, `point_biserial`, `kruskal_epsilon`, `cramers_v`, `theils_u`, `chi2_stat` |
| Distancia no acotada | `exp(−x / scale)` | `wasserstein` (escala 0,5), `kde_ise` (0,1), `mmd` (0,1), `kl` (1,0), `psi` (0,25), delta por par de `mi` (1,0) |
| Delta | `1 / (1 + abs(x))` | `delta_mean`, `delta_median`, `delta_iqr`, `delta_mad`, `cohens_d`, `entropy_delta` |
| Similitud | `clip(x, 0, 1)` | `discriminator` (`2·(1 − AUC)`), `correlation_matrix`, `outliers_coverage` |

La correspondencia es `METRIC_NORMALIZATION_MAP` en `metis/shared/normalization.py`. Varias métricas están construidas para que su valor bruto ya caiga en [0, 1]:

- `energy_distance` usa el coeficiente de energía `H = E(P,Q) / (2·E‖X−Y‖)`, que no crece con el número de columnas.
- `anderson_darling` usa la discrepancia corregida de sesgo dividida por su máximo.
- `chi2_stat` usa el cuadrado de la V de Cramér corregida de sesgo.
- `discriminator` usa `2·(1 − AUC)` de un clasificador CatBoost que separa filas reales de filas sintéticas con validación cruzada de 3 particiones.

## Privacidad

Cada métrica de privacidad calcula ella misma su nota en [0, 1] (1 = lo más privado), **respecto a un control**. El control son filas reales que el generador nunca vio, es decir, el *holdout*:

| Métrica | Nota |
|---|---|
| `mia`, `inference_attack`, `record_linkage` | `e^(−ε̂)`. ε̂ es una cota inferior de confianza de `log(TPR/FPR)` del ataque, auditada con tasas de falsos positivos bajas y con el holdout como no miembros. |
| `k_anonymity`, `l_diversity`, `t_closeness` | `1 − excess risk`. Es la tasa de éxito del ataque sobre las filas de entrenamiento por encima de su tasa sobre las filas del holdout. |
| `dcr` | `1 − risk`. El riesgo es la proporción de filas sintéticas cuya fila real más cercana es una fila de entrenamiento, por encima de la proporción esperada sin memorización. |
| `nnaa` | `1 − clip(loss / 0.5, 0, 1)`. La pérdida es la precisión adversarial del vecino más cercano frente al holdout menos la precisión frente a las filas de entrenamiento. |
| `differential_privacy` | `exp(−ε/2)` del ε declarado. Vale 0 cuando δ ≥ 1/n. |

Consulta [Métricas](../reference/metrics.md#privacy) para la definición de cada una.

## Utilidad { #utility }

La utilidad se armoniza en una **escala absoluta** y no se calibra. 0 es un modelo que ignora las variables y 1 es un modelo entrenado con otra muestra real del mismo tamaño. Sea `m` el ROC AUC macro uno contra el resto (clasificación), el MAE (regresión) o la kappa ponderada cuadrática (objetivo ordinal), y `m0` el mejor modelo sin variables:

```text
gain(x)   = x − m0          (clasificación)      m0 − x   (regresión)
utility_s = clip((g_TTR − l − |gain(m_s) − g_TTR|) / (u − l), 0, 1)
l = z·σ     u = g_TTR − z·√2·σ     z = 1.645
```

Aquí σ es el ruido de muestreo de la ganancia de TTR, que se estima reajustando TTR sobre semimuestras de las filas reales de entrenamiento. La escala es **simétrica**: quedar por encima de la referencia real cuesta lo mismo que quedar por debajo. A menos de `z·√2·σ` de TTR, la nota es 1. Si la tabla real no lleva ninguna señal medible a su tamaño (ganancia de TTR ≤ 3·√2·σ), la utilidad es `not_applicable`. Consulta [Métricas](../reference/metrics.md#utility).

## Valores brutos en los informes

`all_metrics.json` guarda en `details`, para cada métrica, los valores brutos y armonizados por columna o por par. Los agregados `<dimension>_score_raw` de la ejecución son las notas de las dimensiones antes de la calibración.
