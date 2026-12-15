# Agregación

Tras la calibración, METIS combina los valores de las métricas nivel a nivel siguiendo la [taxonomía](taxonomy.md). Cada nivel agrega las **notas del nivel inferior**, nunca los valores brutos de las métricas. Así, una categoría pesa lo mismo tenga las métricas que tenga.

| Nivel | De → a | Operador |
|---|---|---|
| L1 | métricas → subcategoría | media |
| L2 | subcategorías → categoría | media |
| L3 | categorías → dimensión | `ssd` |
| L4 | dimensiones → nota compuesta | `ssd` |

Los operadores son **fijos** en METIS 2.0 (`metis/application/aggregator.py`):

- **Media en L1 y L2.** Una subcategoría contiene métricas que miden lo mismo. Una mediana de unas pocas pasaría por alto un defecto que solo ven algunas.
- **SSD en L3 y L4.** Las dimensiones y las categorías miden cosas distintas. Un fallo en una de ellas no debe diluirse en la media.

Las métricas que cuelgan directamente de una categoría (`utility.log_loss`, `privacy.differential_privacy`) forman un grupo propio en L1.

## El operador `ssd`

`ssd` es el equivalente cierto de una utilidad exponencial, con aversión absoluta al riesgo constante λ. Es coherente con la dominancia estocástica de segundo orden:

```text
ssd(x₁…xₙ) = −(1/λ) · ln( mean( e^(−λ·xᵢ) ) )
```

El resultado queda entre el mínimo y la media de sus entradas. Con λ → 0 es la media. A medida que λ crece, se acerca al peor valor. METIS usa **λ = 3** (`DEFAULT_RISK_AVERSION` en `metis/infrastructure/metrics/aggregation/stochastic_dominance.py`). Con este valor, el fracaso total de una dimensión queda por debajo de una tabla mediocre en las tres, y la nota compuesta nunca se reduce a la peor dimensión sola.

```yaml
aggregation:
  risk_aversion: 3        # λ, debe ser un número positivo
```

## Pesos { #weights }

`aggregation.weights` asigna un peso a cualquier nodo de la taxonomía. Un peso es **relativo solo a los hermanos del nodo** (por defecto vale 1):

```yaml
aggregation:
  weights:
    utility: 2                         # una dimensión, en la nota compuesta
    fidelity.conditional: 2            # una categoría, dentro de fidelidad
    fidelity.marginal.tails: 3         # una subcategoría, dentro de marginal
    fidelity.ks: 0                     # una métrica, dentro de su subcategoría (0 = excluida)
```

| Clave | Nodo |
|---|---|
| `fidelity`, `utility`, `privacy` | Dimensión |
| `fidelity.marginal` | Categoría |
| `fidelity.marginal.tails` | Subcategoría |
| `fidelity.ks` o `fidelity.marginal.tails.ks` | Métrica |

- Un peso de 0 excluye el nodo. Un nodo con todos sus hijos excluidos no tiene nota.
- Con pesos desiguales, la media pasa a ser una media ponderada y `ssd` usa dentro de la esperanza pesos normalizados para que sumen 1.
- Las claves desconocidas, un nodo nombrado dos veces (por ejemplo `fidelity.ks` y `fidelity.marginal.tails.ks`) y los valores negativos o no numéricos lanzan un `ValueError` que enumera las claves válidas.
- Aquí `utility.ml_efficiency` es la **categoría**. La métrica del mismo nombre es `utility.ml_efficiency.aggregate.ml_efficiency`.
- Una métrica que cuelga directamente de una categoría se nombra por su id (`utility.log_loss`) o por `<dimension>.<category>.<name>` (`utility.probabilistic.log_loss`).

## Qué entra y qué no

- Las métricas con estado `not_applicable` no entran. Por ejemplo: ninguna columna de su tipo, ningún *holdout* para la privacidad, ningún objetivo para la utilidad, excluida por la calibración. Aparecen en `<dimension>_not_applicable`.
- Las métricas que **fallaron** (`error`, valor no finito) tampoco entran. Aparecen en `<dimension>_failed_metrics` y `<dimension>_complete` se pone a `false`, de modo que una nota construida con menos métricas queda señalada.
- Una dimensión sin nota finita se queda fuera de la nota compuesta. `composite_families` enumera las dimensiones que entraron.
- Las reglas de dominio nunca entran en una nota. Consulta [Reglas de dominio](domain-rules.md).

## Salida

`summary.aggregates` (y `scores` en `summary.json`) contiene:

| Clave | Contenido |
|---|---|
| `composite_score` | L4 |
| `fidelity_score`, `utility_score`, `privacy_score` | L3 |
| `<dimension>_score_raw` | L3 antes de la calibración (solo cuando se ha calibrado) |
| `hierarchy` | La nota de cada categoría y subcategoría, con recuentos, listas de métricas, pesos aplicados y métricas fallidas (`hierarchy_breakdown` en `summary.json`) |
| `calibrated_metrics`, `calibration_excluded`, `calibration_missing`, `calibration_errors`, `calibration_warnings` | Consulta [Calibración](calibration.md) |
| `composite_score_calibrated` | `false` si la calibración de alguna métrica lanzó un error |
| `composite_weights` | Pesos de las dimensiones, cuando se indican |

!!! note "Archivos de agregadores heredados"
    `calibration.aggregators_file` todavía carga un archivo de agregadores ajustado por METIS 1.x, que sustituye a los operadores anteriores. METIS 2.0 ya no genera estos archivos, y `calibration.tune_aggregators` se ignora.
