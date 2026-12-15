# Types and schema

Every column of the real table gets one type in `data.schema`. The type decides which metrics see the column and how they read it. It also decides which domain rules METIS derives from it. METIS 2.0 has exactly **five** types (`metis/domain/contracts.py`):

| Type | Meaning | Keys | Read as |
|---|---|---|---|
| `nominal` | Categories without order | none | A normalized string (`1`, `1.0` and `" 1 "` are one category, booleans read `true`/`false`) |
| `ordinal` | Categories with an order | `levels` (**required**, first to last) | Two views: the level as a category, and its rank `i/(K−1)` in [0, 1] |
| `continuous` | Any value in a range | `datetime: true` (optional) | A float. Dates and timestamps become seconds since the epoch. |
| `discrete` | Numbers on a closed set or a lattice | `levels` (closed list) **or** `step` (lattice) | A float, by its value |
| `id` | Identifier or anything not to evaluate | none | Excluded from every metric |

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
    visits: discrete            # neither levels nor step
```

A type can be written as a bare string (`weight: continuous`) or as a mapping with `type` and its keys.

## Rules the schema enforces

- `ordinal` without `levels` is an error.
- `step` must be positive and is only valid on `discrete`.
- `datetime: true` is only valid on `continuous`.
- A `discrete` column with neither `levels` nor `step` takes as its domain the real column's values, when there are few of them.

## How each type is used

**Ordinal.** Each metric takes the view that matches what it measures:

- **Frequencies and contingency** use the level. This covers TVD, JS, Cramér's V, χ², and the quasi-identifiers of k-anonymity, l-diversity and t-closeness.
- **Distances and order** use the rank. This covers KS, Wasserstein, Pearson, Spearman, MMD, the energy distance, the rank against nominal columns in num–cat pairs, and the record distances of DCR, NNAA, MIA and record linkage (Gower's ordinal distance).
- **Models** use both. This covers CatBoost in utility and the attacker of the inference attack. An ordinal *target* is scored with quadratic weighted kappa.

Within one metric, each pair of variables is counted once.

**Discrete.** A discrete column is compared by its values, like a number. Whether a value belongs to its declared domain (2.5 children) is a domain rule: the schema adds it automatically, and it is reported on the [domain-rules axis](domain-rules.md), not in fidelity.

**Continuous with `datetime: true`.** Dates and timestamps are compared in seconds. A continuous column whose real values parse as dates is read the same way even without the flag.

**Unreadable values.** A synthetic value the caster cannot read, such as an unknown ordinal level or an unparsable number, is treated as missing. It is counted in the run artifacts (`synth_cells_invalid`, `synth_rows_with_invalid`) and reported in the warnings. Missing values are kept: each metric uses the values it has, or encodes missingness explicitly.

## Inferring a schema

```bash
metis infer-schema data/real/train.csv [--sep ";"]
```

This prints a `schema:` block to review. It is never applied silently. The rules live in `metis/infrastructure/typing/` and close every doubt with a conservative choice that they write as a comment:

| Column looks like | Proposed type |
|---|---|
| Identifier candidate (one distinct value per row), non-tabular blob (file paths, base64), empty column | `id` |
| Non-numeric categories, constant, free text, booleans | `nominal` |
| Integers with at most 10 distinct values (`code_cardinality`) | `nominal` (a category code: only you can say it is a quantity) |
| Dates in one consistent format | `continuous` with `datetime: true` |
| Numbers with at most 20 distinct values (`enumerable`) | `discrete` with `levels` |
| Numbers on a regular lattice | `discrete` with `step` |
| Numbers on a lattice regular in orders of magnitude | `discrete` with `log_step` (informative: METIS reads it as `discrete` without `levels` or `step`) |
| Numbers on a grid too fine to matter (≥ 1000 values in the p1–p99 core) | `continuous` |

!!! warning "Ordinals are never inferred"
    Whether categories are ordered, and in which order, cannot be read from the values. The inference proposes `nominal`. Change it to `ordinal` with `levels` where the order matters.

The thresholds are fields of `metis.infrastructure.typing.InferenceThresholds`. From Python:

```python
from metis.infrastructure.typing import infer_schema, InferenceThresholds

inferred = infer_schema(df, InferenceThresholds(code_cardinality=5))
inferred.schema   # {column: {"type": ..., ...}}
inferred.notes    # {column: [reasons and doubts]}
```

### `schema: auto`

`data.schema: auto` applies the same inference to the real table at run time. The inferred schema and its notes are published in the run artifacts (`inferred_schema`). Use it for exploration only, because it can never produce an ordinal.

## Migrating from METIS 1.x

The 1.x types raise an error that names their replacement:

| 1.x type | METIS 2.0 |
|---|---|
| `categorical` | `nominal` |
| `boolean` | `nominal` |
| `text` | `nominal` |
| `code_numeric` | `nominal` |
| `datetime` | `continuous` with `datetime: true` |
| `geospatial` | `continuous` |

The `ranges` key of a discrete column is also rejected. Use `levels` for its values, or `step` for its lattice.
