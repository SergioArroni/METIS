# Reglas de dominio

Algunos defectos no son de distribución. Una presión diastólica por encima de la sistólica, 2,5 hijos o un número de embarazos en alguien que no puede quedarse embarazada son ejemplos. METIS 2.0 comprueba esas **reglas de dominio** en cada fila sintética y las informa en un eje propio. Este eje es **transversal**: nunca entra en las notas de fidelidad, utilidad o privacidad, y la evaluación siempre sigue adelante.

El código está en `metis/infrastructure/constraints/` (`validation.py`, `rules.py`).

## De dónde salen las reglas

Las reglas siempre se declaran y nunca se estiman a partir de los datos. Tienen dos fuentes:

1. **El esquema** (`from_schema: true`, el valor por defecto). Lo que ya dijiste al tipar las columnas se convierte en regla:
    - `ordinal` (o `nominal`) con `levels` → el valor debe ser uno de los niveles;
    - `discrete` con `levels` → el valor debe ser uno de ellos;
    - `discrete` con `step` → el valor debe caer en la rejilla `k · step`. Para una rejilla que no empieza en 0, añade en su lugar una regla `grid` con un `origin`.
2. **`data.constraints.rules`**: el conocimiento del dominio y las leyes físicas que añadas.

## Configuración

```yaml
data:
  constraints:
    missing: not_applicable   # not_applicable | violates | any_category
    tolerance: 0.0            # mayor proporción de violaciones que aún es "ok", en [0, 1)
    from_schema: true         # deriva reglas del esquema
    domains: {}               # valores que puede representar una condición ausente (any_category)
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}
      - range: {column: age, low: 0, high: 120}
      - allowed: {column: smoke, values: [0, 1]}
      - grid: {column: dose_mg, step: 2.5, origin: 0}
      - linear: {terms: {rent: 1, food: 1, other: 1}, op: "<=", bound: 5000}
      - derived: {column: bmi, inputs: [weight, height_sq], function: ratio, rtol: 0.01}
      - present: {column: age}
      - absent: {column: pregnancies_if_male}
      - conditional:
          if_column: sex
          if_values: [male]
          then:
            - allowed: {column: pregnancies, values: [0]}
```

Una clave desconocida bajo `data.constraints`, un tipo de regla desconocido o una regla mal formada lanzan un `ConfigError`. Una regla que nombra una columna que no está en la tabla sintética también lo lanza.

## Tipos de regla

| Tipo | Campos | Se cumple cuando |
|---|---|---|
| `range` | `column`, `low`, `high` (se puede omitir cualquiera de los dos) | `low ≤ column ≤ high` |
| `allowed` | `column`, `values` | El valor es uno de `values` (`1`, `1.0` y `"1"` coinciden) |
| `grid` | `column`, `step`, `origin` (0 por defecto) | `column = origin + k·step` para algún entero `k` |
| `compare` | `left`, `op`, `right` (columna o número), `offset` (0 por defecto) | `left op right + offset`, con `op` en `<`, `<=`, `>`, `>=`, `==`, `!=` |
| `linear` | `terms` (`{column: coefficient}`), `op`, `bound` | `Σ aᵢ·columnᵢ op bound` |
| `derived` | `column`, `inputs`, `function` (`ratio` por defecto), `rtol` (1e-6 por defecto), `atol` (0 por defecto) | `column = function(*inputs)` dentro de `atol + rtol·abs(expected)` |
| `present` | `column` | El valor no está ausente |
| `absent` | `column` | El valor está ausente |
| `conditional` | `if_column`, `if_values`, `then` (una lista de reglas no condicionales) | Si `if_column` está en `if_values`, se cumplen todas las reglas de `then` |

Toda regla acepta un `name` opcional, que se usa como su etiqueta en el informe. Las funciones incorporadas para `derived` son `ratio`, `product`, `sum` y `difference`. Registra otras desde Python con `metis.infrastructure.constraints.register_function(name, fn)`. Los condicionales no se pueden anidar.

## Valores ausentes

La tasa de violación depende de lo que signifique un valor ausente. Lo declaras una sola vez para todas las reglas con `missing`:

| `missing` | Una regla que necesita un valor ausente… |
|---|---|
| `not_applicable` (por defecto) | No se activa: la fila no se cuenta |
| `violates` | Se incumple |
| `any_category` | En un `conditional` con la condición ausente, la fila es válida si cumple el consecuente para **algún** valor de la columna de la condición (tomado de `domains` o, por defecto, de los valores que nombran los condicionales sobre esa columna). En otro caso, igual que `not_applicable`. |

## Informe

Cada regla se comprueba en la tabla sintética y, si tiene las columnas, en la real. Si los datos **reales** incumplen una regla, o la regla está mal declarada o los datos reales están sucios. En ese caso el informe lo dice en lugar de culpar al generador.

El informe es `constraints` en `summary.json` (y en los artefactos de la ejecución):

```json
{
  "ok": false,
  "n_rules": 3,
  "n_failed": 1,
  "missing": "not_applicable",
  "tolerance": 0.0,
  "synthetic_rows_violating_any": 41,
  "synthetic_rows_violating_any_rate": 0.0205,
  "rules": [
    {
      "rule": "...",
      "kind": "compare",
      "origin": "user",
      "columns": ["ap_lo", "ap_hi"],
      "ok": false,
      "compliance": 0.9795,
      "synthetic": {"rows": 2000, "rows_checked": 2000, "violations": 41,
                    "violation_rate": 0.0205, "violation_rate_ci95": [0.0151, 0.0277]},
      "real": {"rows": 2000, "rows_checked": 2000, "violations": 0,
               "violation_rate": 0.0, "violation_rate_ci95": [0.0, 0.0019]},
      "examples": [{"row": 17, "ap_lo": 90, "ap_hi": 80}]
    }
  ]
}
```

Las cifras de arriba son ilustrativas. Para cada regla, el informe da:

- `violation_rate`: la proporción de las filas a las que se aplica la regla que la incumplen;
- `violation_rate_ci95`: el intervalo de **Wilson** al 95 % de esa proporción, que sigue siendo válido en 0 y en 1;
- `ok`: si `violation_rate ≤ tolerance`;
- `origin`: `schema` o `user`;
- `examples`: hasta cinco filas que la incumplen, con los valores que lee la regla.

Cada regla que no está `ok` añade además un aviso a la ejecución (`constraint violated: …`), y lo mismo hace cada regla que incumple la tabla real. Las reglas se comprueban sobre toda la tabla sintética tal como llega, antes de llevar la real y la sintética al mismo tamaño.
