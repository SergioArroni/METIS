# Domain rules

Some defects are not distributional. A diastolic pressure above the systolic one, 2.5 children, or a pregnancy count for someone who cannot be pregnant are all examples. METIS 2.0 checks such **domain rules** on every synthetic row and reports them on their own axis. This axis is **transversal**: it never enters the fidelity, utility or privacy scores, and the evaluation always goes on.

The code is in `metis/infrastructure/constraints/` (`validation.py`, `rules.py`).

## Where rules come from

Rules are always declared, never estimated from the data. They have two sources:

1. **The schema** (`from_schema: true`, the default). What you already said when typing the columns becomes a rule:
    - `ordinal` (or `nominal`) with `levels` → the value must be one of the levels;
    - `discrete` with `levels` → the value must be one of them;
    - `discrete` with `step` → the value must lie on the lattice `k · step`. For a lattice not anchored at 0, add a `grid` rule with an `origin` instead.
2. **`data.constraints.rules`**: domain knowledge and physical laws you add.

## Configuration

```yaml
data:
  constraints:
    missing: not_applicable   # not_applicable | violates | any_category
    tolerance: 0.0            # largest violation share still "ok", in [0, 1)
    from_schema: true         # derive rules from the schema
    domains: {}               # values a missing condition may stand for (any_category)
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

Unknown keys under `data.constraints`, an unknown rule kind, or a malformed rule raise a `ConfigError`. A rule naming a column that is not in the synthetic table also raises one.

## Rule kinds

| Kind | Fields | Holds when |
|---|---|---|
| `range` | `column`, `low`, `high` (either may be omitted) | `low ≤ column ≤ high` |
| `allowed` | `column`, `values` | The value is one of `values` (`1`, `1.0` and `"1"` match) |
| `grid` | `column`, `step`, `origin` (default 0) | `column = origin + k·step` for some integer `k` |
| `compare` | `left`, `op`, `right` (column or number), `offset` (default 0) | `left op right + offset`, with `op` in `<`, `<=`, `>`, `>=`, `==`, `!=` |
| `linear` | `terms` (`{column: coefficient}`), `op`, `bound` | `Σ aᵢ·columnᵢ op bound` |
| `derived` | `column`, `inputs`, `function` (default `ratio`), `rtol` (default 1e-6), `atol` (default 0) | `column = function(*inputs)` within `atol + rtol·abs(expected)` |
| `present` | `column` | The value is not missing |
| `absent` | `column` | The value is missing |
| `conditional` | `if_column`, `if_values`, `then` (a list of non-conditional rules) | If `if_column` is in `if_values`, every rule of `then` holds |

Every rule accepts an optional `name`, which is used as its label in the report. The built-in functions for `derived` are `ratio`, `product`, `sum` and `difference`. Register more from Python with `metis.infrastructure.constraints.register_function(name, fn)`. Conditionals cannot be nested.

## Missing values

The violation rate depends on what a missing value means. You declare this once for all rules with `missing`:

| `missing` | A rule that needs a missing value… |
|---|---|
| `not_applicable` (default) | Does not fire: the row is not counted |
| `violates` | Is violated |
| `any_category` | For a `conditional` with a missing condition: the row is valid if it satisfies the consequent for **some** value of the condition column (from `domains`, or by default the values named by the conditionals on that column). Otherwise the same as `not_applicable`. |

## Report

Each rule is checked on the synthetic table and, when it has the columns, on the real one. A rule that the **real** data break is either wrongly declared or the real data are dirty. The report then says so instead of blaming the generator.

The report is `constraints` in `summary.json` (and in the run artifacts):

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

The figures above are illustrative. For each rule the report gives:

- `violation_rate`: the share of the rows the rule applies to that break it;
- `violation_rate_ci95`: the 95 % **Wilson** score interval of that share, which stays valid at 0 and at 1;
- `ok`: whether `violation_rate ≤ tolerance`;
- `origin`: `schema` or `user`;
- `examples`: up to five violating rows, with the values the rule reads.

Every rule that is not `ok` also adds a run warning (`constraint violated: …`), as does every rule the real table breaks. The rules are checked on the whole synthetic table as given, before real and synthetic are brought to the same size.
