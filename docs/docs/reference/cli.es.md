# CLI

El comando `metis` se instala con el paquete (`metis = "metis.interface.cli:main"`). `python -m metis` es equivalente.

```text
metis {evaluate,calibrate,infer-schema,version} ...
```

Sin subcomando, muestra la ayuda. Cada subcomando configura el registro de mensajes (logging) en la consola.

## `metis evaluate`

Ejecuta el proceso completo a partir de una configuración YAML.

```bash
metis evaluate --config config.yaml
metis evaluate -c config.yaml
```

| Opción | Obligatoria | Descripción |
|---|---|---|
| `--config`, `-c` | sí | Ruta a la configuración YAML |

Calibra (o carga las cotas de la caché) cuando la configuración tiene una sección `calibration`. Escribe los informes de `report.formats` en `report.output_dir`. Muestra:

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample      # una línea por cada aviso de calibración
```

Código de salida 0 si todo va bien. Si falla, escribe `Error: <message>` en stderr y sale con 1.

## `metis calibrate`

Mide y guarda en caché las cotas de calibración por métrica de la tabla real.

```bash
metis calibrate --config config.yaml
metis calibrate -c config.yaml -n 20
```

| Opción | Obligatoria | Descripción |
|---|---|---|
| `--config`, `-c` | sí | Ruta a la configuración YAML |
| `--iterations`, `-n` | no | Sustituye `calibration.n_iterations` |

Usa los mismos valores por defecto, la misma semilla y la misma caché que el paso de calibración de `evaluate`, así que un `evaluate` posterior con la misma configuración encuentra las cotas. Muestra `Calibration complete:` seguido del resumen de las cotas. `data.synthetic` tiene que estar en la configuración, pero puede ser `"None"`. `python -m metis.calibrate --config …` es un alias.

## `metis infer-schema`

Propone un esquema para un CSV real.

```bash
metis infer-schema data/real/train.csv
metis infer-schema data/real/train.csv --sep ";" > schema.yaml
```

| Argumento | Obligatorio | Descripción |
|---|---|---|
| `csv` | sí | Ruta a la tabla real (CSV) |
| `--sep` | no | Separador CSV. Por defecto se detecta solo. |

Muestra un bloque `schema:`, con una línea por columna, precedida de las notas de esa columna como comentarios YAML:

```yaml
schema:
  # <column>: <por qué se le dio ese tipo, y cualquier duda>
  <column>: {type: discrete, step: 1.0}
```

Revisa el resultado antes de usarlo. Las ordinales nunca se infieren. Consulta [Tipos y esquema](../concepts/types-and-schema.md#inferring-a-schema).

## `metis version`

```bash
metis version
```

Muestra `METIS` seguido de la cadena de versión del paquete `metis` instalado.

## Benchmark

El benchmark no tiene subcomando. Ejecútalo desde Python con `BenchmarkOrchestrator` (consulta [Benchmark](../guides/benchmark.md)).
