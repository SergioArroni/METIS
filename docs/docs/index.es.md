# METIS 2.0

METIS evalúa **datos tabulares sintéticos** frente a la tabla real que imitan. Mide tres dimensiones: **fidelidad**, **utilidad** y **privacidad**. También informa de si las filas sintéticas respetan las **reglas de dominio** que declares.

```bash
pip install metis-val
metis infer-schema data/real/train.csv      # borrador de los tipos de columna
metis calibrate --config config.yaml        # anclas para esta tabla real
metis evaluate  --config config.yaml        # notas e informes
```

## Qué te da una ejecución

| Salida | Dónde | Significado |
|---|---|---|
| `composite_score` | `summary.json`, `summary.md` | Fidelidad, utilidad y privacidad combinadas con un operador con aversión al riesgo |
| `fidelity_score`, `utility_score`, `privacy_score` | ídem | Una nota por dimensión, en [0, 1], 1 = la mejor |
| `hierarchy` | `summary.json` (`hierarchy_breakdown`) | Nota de cada categoría y subcategoría |
| Valores por métrica | `all_metrics.json` | Valor armonizado de cada métrica, con sus detalles (valores brutos por columna o par, motivos) |
| `calibrated_metrics` | `summary.json` | Valor de cada métrica calibrada tras la calibración |
| `calibration_warnings` | `summary.json`, salida de la CLI | Métricas muy por debajo de lo que obtiene otra muestra real |
| `constraints` | `summary.json` | Proporción de filas sintéticas que incumplen cada regla de dominio, con un intervalo al 95 % |

## Cómo puntúa METIS 2.0

1. **Tipado.** Cada columna tiene uno de cinco tipos: `nominal`, `ordinal`, `continuous`, `discrete` o `id`. Consulta [Tipos y esquema](concepts/types-and-schema.md).
2. **Armonización.** Cada métrica lleva su valor bruto a [0, 1], con 1 como mejor valor. Consulta [Armonización](concepts/harmonization.md).
3. **Calibración.** Las métricas de fidelidad y privacidad se reescalan una a una entre dos anclas empíricas medidas sobre la tabla real. Una muestra real no vista obtiene 1. El ruido o una copia exacta obtienen 0. Consulta [Calibración](concepts/calibration.md).
4. **Agregación.** Las métricas se combinan en subcategorías, categorías, dimensiones y una nota compuesta. Los operadores son fijos: la media en los dos niveles inferiores y un equivalente cierto de dominancia estocástica de segundo orden en los dos superiores. Consulta [Agregación](concepts/aggregation.md).
5. **Reglas de dominio.** Se comprueban fila a fila y se informan aparte de las notas. Consulta [Reglas de dominio](concepts/domain-rules.md).

!!! info "Holdout"
    Las métricas de privacidad basadas en el dataset comparan las filas de entrenamiento del generador con filas reales que nunca vio. Pásale a METIS ese ***holdout*** (`data.holdout` en YAML, `holdout=` en Python). Sin él, esas ocho métricas no se aplican.

## Las tres dimensiones

| Dimensión | Categorías |
|---|---|
| Fidelidad | global, marginal, conditional |
| Utilidad | ml_efficiency, probabilistic |
| Privacidad | dataset_based, mechanism_based |

La lista completa está en [Métricas](reference/metrics.md).

## Por dónde seguir

- [Instalación](getting-started/installation.md)
- [Inicio rápido](getting-started/quickstart.md): de un CSV a un informe en cinco comandos
- [Configuración](getting-started/configuration.md): recorrido por un YAML completo
- [Cambios](changelog.md): qué cambió en METIS 2.0

El método se describe en el artículo de METIS (en preparación). El código fuente está en [github.com/SergioArroni/METIS](https://github.com/SergioArroni/METIS) con licencia MIT.
