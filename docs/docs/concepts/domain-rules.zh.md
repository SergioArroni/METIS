# 领域规则

有些缺陷与分布无关。比如舒张压高于收缩压、2.5 个孩子，或者为不可能怀孕的人记录了怀孕次数。METIS 会在每一行合成数据上检查这类**领域规则**，并在单独的轴上报告。这个轴是**横向的**：它从不进入保真度、效用或隐私分数，评估也总会继续进行。

代码在 `metis/infrastructure/constraints/`（`validation.py`、`rules.py`）。

## 规则从哪里来

规则总是声明出来的，从不从数据中估计。它们有两个来源：

1. **模式**（`from_schema: true`，默认）。为列指定类型时已经说明的内容会变成规则：
    - 带 `levels` 的 `ordinal`（或 `nominal`）→ 值必须是其中一个水平；
    - 带 `levels` 的 `discrete` → 值必须是其中之一；
    - 带 `step` 的 `discrete` → 值必须落在格点 `k · step` 上。如果格点不以 0 为起点，请改为添加带 `origin` 的 `grid` 规则。
2. **`data.constraints.rules`**：你补充的领域知识和物理规律。

## 配置

```yaml
data:
  constraints:
    missing: not_applicable   # not_applicable | violates | any_category
    tolerance: 0.0            # 仍视为 "ok" 的最大违规比例，取值 [0, 1)
    from_schema: true         # 从模式推导规则
    domains: {}               # 缺失的条件可能代表的值（any_category）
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

`data.constraints` 下出现未知键、未知规则类型或格式错误的规则时，会抛出 `ConfigError`。规则引用了合成表中不存在的列，同样会抛出该错误。

## 规则类型

| 类型 | 字段 | 成立条件 |
|---|---|---|
| `range` | `column`、`low`、`high`（任一可省略） | `low ≤ column ≤ high` |
| `allowed` | `column`、`values` | 值是 `values` 之一（`1`、`1.0` 和 `"1"` 视为相同） |
| `grid` | `column`、`step`、`origin`（默认 0） | 存在整数 `k` 使 `column = origin + k·step` |
| `compare` | `left`、`op`、`right`（列或数字）、`offset`（默认 0） | `left op right + offset`，`op` 取 `<`、`<=`、`>`、`>=`、`==`、`!=` 之一 |
| `linear` | `terms`（`{column: coefficient}`）、`op`、`bound` | `Σ aᵢ·columnᵢ op bound` |
| `derived` | `column`、`inputs`、`function`（默认 `ratio`）、`rtol`（默认 1e-6）、`atol`（默认 0） | 在 `atol + rtol·abs(expected)` 范围内 `column = function(*inputs)` |
| `present` | `column` | 值不缺失 |
| `absent` | `column` | 值缺失 |
| `conditional` | `if_column`、`if_values`、`then`（非条件规则的列表） | 如果 `if_column` 在 `if_values` 中，则 `then` 中的每条规则都成立 |

每条规则都可以带一个可选的 `name`，用作报告中的标签。`derived` 的内置函数有 `ratio`、`product`、`sum` 和 `difference`。可以在 Python 中用 `metis.infrastructure.constraints.register_function(name, fn)` 注册更多函数。条件规则不能嵌套。

## 缺失值

违规率取决于缺失值的含义。用 `missing` 为所有规则统一声明一次：

| `missing` | 需要用到缺失值的规则…… |
|---|---|
| `not_applicable`（默认） | 不触发：该行不计入 |
| `violates` | 视为违规 |
| `any_category` | 对于条件缺失的 `conditional`：只要条件列取**某个**值时该行满足结论，该行就有效（取值来自 `domains`，默认是该列上各条件规则中出现的值）。其他情况与 `not_applicable` 相同。 |

## 报告

每条规则都会在合成表上检查；如果真实表含有相关列，也会在真实表上检查。如果**真实**数据违反了某条规则，说明要么规则声明有误，要么真实数据不干净。这时报告会如实指出，而不是归咎于生成器。

报告是 `summary.json`（以及运行产物）中的 `constraints`：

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

以上数字仅作示例。对每条规则，报告给出：

- `violation_rate`：规则适用的行中违反该规则的比例；
- `violation_rate_ci95`：该比例的 95 % **Wilson** 得分区间，在 0 和 1 处依然有效；
- `ok`：是否满足 `violation_rate ≤ tolerance`；
- `origin`：`schema` 或 `user`；
- `examples`：最多五个违规行，附带规则读取的值。

每条不 `ok` 的规则都会额外产生一条运行警告（`constraint violated: …`），真实表违反的每条规则也是如此。规则在原样给出的整张合成表上检查，发生在真实表和合成表被调整到相同大小之前。
