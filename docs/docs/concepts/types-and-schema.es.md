# Tipos y esquema

Cada columna de la tabla real recibe un tipo en `data.schema`. El tipo decide qué métricas ven la columna y cómo la leen. También decide qué reglas de dominio deriva METIS de ella. METIS 2.0 tiene exactamente **cinco** tipos (`metis/domain/contracts.py`):

| Tipo | Significado | Claves | Se lee como |
|---|---|---|---|
| `nominal` | Categorías sin orden | ninguna | Una cadena normalizada (`1`, `1.0` y `" 1 "` son una misma categoría; los booleanos se leen `true`/`false`) |
| `ordinal` | Categorías con orden | `levels` (**obligatoria**, de la primera a la última) | Dos vistas: el nivel como categoría y su rango `i/(K−1)` en [0, 1] |
| `continuous` | Cualquier valor dentro de un intervalo | `datetime: true` (opcional) | Un número real. Las fechas y marcas de tiempo pasan a segundos desde la época Unix. |
| `discrete` | Números en un conjunto cerrado o en una rejilla | `levels` (lista cerrada) **o** `step` (rejilla) | Un número real, por su valor |
| `id` | Identificador o cualquier cosa que no deba evaluarse | ninguna | Excluida de todas las métricas |

```yaml
data:
  schema:
    patient_id: id
    sex: nominal
    education: {type: ordinal, levels: [primary, secondary, university]}
    weight: continuous
    admission: {type: continuous, datetime: true}
    children: {type: discrete, levels: [0, 1, 2, 3, 4, 5]}
    height_cm: {type: discrete, step: 1}
    visits: discrete            # ni levels ni step
```

Un tipo puede escribirse como una cadena sola (`weight: continuous`) o como un diccionario con `type` y sus claves.

## Reglas que impone el esquema

- Un `ordinal` sin `levels` es un error.
- `step` debe ser positivo y solo vale en `discrete`.
- `datetime: true` solo vale en `continuous`.
- Una columna `discrete` sin `levels` ni `step` toma como dominio los valores de la columna real, cuando son pocos.

## Cómo se usa cada tipo

**Ordinal.** Cada métrica toma la vista que corresponde a lo que mide:

- **Frecuencias y contingencia** usan el nivel. Esto abarca TVD, JS, la V de Cramér, χ² y los cuasiidentificadores de k-anonimato, l-diversidad y t-proximidad.
- **Distancias y orden** usan el rango. Esto abarca KS, Wasserstein, Pearson, Spearman, MMD, la distancia de energía, el rango frente a columnas nominales en los pares num–cat y las distancias entre registros de DCR, NNAA, MIA y el enlace de registros (distancia ordinal de Gower).
- **Los modelos** usan las dos. Esto abarca CatBoost en utilidad y el atacante del ataque de inferencia. Un *objetivo* ordinal se puntúa con la kappa ponderada cuadrática.

Dentro de una misma métrica, cada par de variables se cuenta una sola vez.

**Discreto.** Una columna discreta se compara por sus valores, como un número. Que un valor pertenezca a su dominio declarado (2,5 hijos) es una regla de dominio: el esquema la añade automáticamente y se informa en el [eje de reglas de dominio](domain-rules.md), no en fidelidad.

**Continuo con `datetime: true`.** Las fechas y marcas de tiempo se comparan en segundos. Una columna continua cuyos valores reales se interpretan como fechas se lee igual aunque no lleve la marca.

**Valores ilegibles.** Un valor sintético que el conversor no puede leer, como un nivel ordinal desconocido o un número que no se puede interpretar, se trata como ausente. Se cuenta en los artefactos de la ejecución (`synth_cells_invalid`, `synth_rows_with_invalid`) y se informa en los avisos. Los valores ausentes se conservan: cada métrica usa los valores que tiene o codifica la ausencia de forma explícita.

## Inferir un esquema { #inferring-a-schema }

```bash
metis infer-schema data/real/train.csv [--sep ";"]
```

Esto imprime un bloque `schema:` para revisarlo. Nunca se aplica sin avisar. Las reglas están en `metis/infrastructure/typing/` y resuelven cada duda con una opción conservadora que dejan escrita como comentario:

| La columna parece | Tipo propuesto |
|---|---|
| Candidata a identificador (un valor distinto por fila), contenido no tabular (rutas de archivo, base64), columna vacía | `id` |
| Categorías no numéricas, constante, texto libre, booleanos | `nominal` |
| Enteros con 10 valores distintos como mucho (`code_cardinality`) | `nominal` (un código de categoría: solo tú puedes decir que es una cantidad) |
| Fechas con un formato coherente | `continuous` con `datetime: true` |
| Números con 20 valores distintos como mucho (`enumerable`) | `discrete` con `levels` |
| Números en una rejilla regular | `discrete` con `step` |
| Números en una rejilla regular en órdenes de magnitud | `discrete` con `log_step` (informativo: METIS lo lee como `discrete` sin `levels` ni `step`) |
| Números en una rejilla demasiado fina para importar (≥ 1000 valores en el núcleo p1–p99) | `continuous` |

!!! warning "Los ordinales nunca se infieren"
    Si las categorías tienen orden, y cuál es, no puede leerse en los valores. La inferencia propone `nominal`. Cámbialo a `ordinal` con `levels` donde el orden importe.

Los umbrales son campos de `metis.infrastructure.typing.InferenceThresholds`. Desde Python:

```python
from metis.infrastructure.typing import infer_schema, InferenceThresholds

inferred = infer_schema(df, InferenceThresholds(code_cardinality=5))
inferred.schema   # {columna: {"type": ..., ...}}
inferred.notes    # {columna: [motivos y dudas]}
```

### `schema: auto`

`data.schema: auto` aplica la misma inferencia a la tabla real en tiempo de ejecución. El esquema inferido y sus notas se publican en los artefactos de la ejecución (`inferred_schema`). Úsalo solo para explorar, porque nunca puede producir un ordinal.

## Migrar desde METIS 1.x

Los tipos de 1.x lanzan un error que nombra su sustituto:

| Tipo de 1.x | METIS 2.0 |
|---|---|
| `categorical` | `nominal` |
| `boolean` | `nominal` |
| `text` | `nominal` |
| `code_numeric` | `nominal` |
| `datetime` | `continuous` con `datetime: true` |
| `geospatial` | `continuous` |

La clave `ranges` de una columna discreta también se rechaza. Usa `levels` para sus valores o `step` para su rejilla.
