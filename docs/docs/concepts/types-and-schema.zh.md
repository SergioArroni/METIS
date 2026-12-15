# 类型与模式

真实表的每一列在 `data.schema` 中都有一个类型。类型决定哪些指标能看到这一列、如何读取它，也决定 METIS 从中推导出哪些领域规则。METIS 恰好有**五种**类型（`metis/domain/contracts.py`）：

| 类型 | 含义 | 键 | 读取方式 |
|---|---|---|---|
| `nominal` | 无序类别 | 无 | 规范化后的字符串（`1`、`1.0` 和 `" 1 "` 是同一个类别，布尔值读作 `true`/`false`） |
| `ordinal` | 有序类别 | `levels`（**必填**，从第一个到最后一个） | 两种视图：作为类别的水平，以及它在 [0, 1] 中的秩 `i/(K−1)` |
| `continuous` | 某个区间内的任意值 | `datetime: true`（可选） | 浮点数。日期和时间戳转换为自纪元起的秒数。 |
| `discrete` | 取值于有限集合或格点上的数 | `levels`（有限列表）**或** `step`（格点） | 浮点数，按其数值 |
| `id` | 标识符或任何不参与评估的列 | 无 | 不参与任何指标 |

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
    visits: discrete            # 既没有 levels 也没有 step
```

类型可以写成单独的字符串（`weight: continuous`），也可以写成包含 `type` 及其键的映射。

## 模式强制执行的规则

- 没有 `levels` 的 `ordinal` 是错误。
- `step` 必须为正，且只能用于 `discrete`。
- `datetime: true` 只能用于 `continuous`。
- 既没有 `levels` 也没有 `step` 的 `discrete` 列，在真实列取值较少时，以这些取值作为其值域。

## 各类型如何使用

**Ordinal。** 每个指标选用与其测量内容相符的视图：

- **频数和列联**使用水平。包括 TVD、JS、Cramér's V、χ²，以及 k-anonymity、l-diversity 和 t-closeness 的准标识符。
- **距离和顺序**使用秩。包括 KS、Wasserstein、Pearson、Spearman、MMD、能量距离、num–cat 对中与名义列比较时的秩，以及 DCR、NNAA、MIA 和 record linkage 的记录距离（Gower 有序距离）。
- **模型**两者都用。包括效用中的 CatBoost 和推断攻击中的攻击者。有序*目标变量*用二次加权 kappa 评分。

在同一个指标内，每对变量只计一次。

**Discrete。** 离散列按数值比较，与数字一样。值是否属于声明的值域（比如 2.5 个孩子）属于领域规则：模式会自动添加该规则，并在[领域规则轴](domain-rules.md)上报告，而不是在保真度中报告。

**带 `datetime: true` 的 continuous。** 日期和时间戳按秒比较。即使没有这个标志，真实值能解析为日期的连续列也会按同样方式读取。

**无法读取的值。** 转换器无法读取的合成值，例如未知的有序水平或无法解析的数字，会被当作缺失值。它们会计入运行产物（`synth_cells_invalid`、`synth_rows_with_invalid`），并在警告中报告。缺失值会保留：每个指标使用已有的值，或者显式编码缺失。

## 推断模式 { #inferring-a-schema }

```bash
metis infer-schema data/real/train.csv [--sep ";"]
```

该命令打印一个 `schema:` 块供你检查，绝不会被静默应用。推断规则位于 `metis/infrastructure/typing/`，每个不确定之处都用保守的选择解决，并把理由写成注释：

| 列的特征 | 建议类型 |
|---|---|
| 标识符候选（每行一个不同值）、非表格数据块（文件路径、base64）、空列 | `id` |
| 非数值类别、常量、自由文本、布尔值 | `nominal` |
| 不同值不超过 10 个的整数（`code_cardinality`） | `nominal`（类别编码：只有你能判断它是不是数量） |
| 格式一致的日期 | 带 `datetime: true` 的 `continuous` |
| 不同值不超过 20 个的数字（`enumerable`） | 带 `levels` 的 `discrete` |
| 落在规则格点上的数字 | 带 `step` 的 `discrete` |
| 落在按数量级规则排列的格点上的数字 | 带 `log_step` 的 `discrete`（仅供参考：METIS 将其读作没有 `levels` 或 `step` 的 `discrete`） |
| 落在细到无关紧要的网格上的数字（p1–p99 主体中 ≥ 1000 个值） | `continuous` |

!!! warning "有序类型从不推断"
    类别是否有序、按什么顺序，无法从值本身看出来。推断会给出 `nominal`。在顺序重要的地方，请改为带 `levels` 的 `ordinal`。

阈值是 `metis.infrastructure.typing.InferenceThresholds` 的字段。在 Python 中：

```python
from metis.infrastructure.typing import infer_schema, InferenceThresholds

inferred = infer_schema(df, InferenceThresholds(code_cardinality=5))
inferred.schema   # {column: {"type": ..., ...}}
inferred.notes    # {column: [理由与疑点]}
```

### `schema: auto`

`data.schema: auto` 在运行时对真实表执行同样的推断。推断出的模式及其说明会发布在运行产物中（`inferred_schema`）。它永远不会产生 ordinal，所以只适合探索使用。
