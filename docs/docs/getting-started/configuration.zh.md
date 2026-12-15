# 配置

一次 METIS 运行由一个 YAML 文件描述。`metis evaluate`、`metis calibrate` 和基准测试都使用同一个文件。本页以 `metis/configs/config_cardio.yaml` 为基础，逐段讲解一个完整的文件。所有键都列在 [YAML 参考](../reference/configuration.md)中。

```yaml
# ── 1. 数据 ─────────────────────────────────────────────────────────────
data:
  real: "data/real/cardio_train.csv"     # 生成器训练时使用的行
  synthetic: "data/synth/cardio_ctgan.csv"
  holdout: "data/real/cardio_holdout.csv" # 生成器从未见过的真实行
  target: "cardio"
  task_type: "classification"            # 或 "regression"
  real_separator: ","
  synth_separator: ","

  schema:
    age: continuous
    gender: nominal
    height: {type: discrete, step: 1}
    weight: continuous
    ap_hi: {type: discrete, step: 1}
    ap_lo: {type: discrete, step: 1}
    cholesterol: {type: ordinal, levels: [1, 2, 3]}
    gluc: {type: ordinal, levels: [1, 2, 3]}
    smoke: nominal
    alco: nominal
    active: nominal
    cardio: nominal

  constraints:                           # 领域规则，单独报告
    tolerance: 0.0
    rules:
      - compare: {left: ap_lo, op: "<=", right: ap_hi}
      - range: {column: weight, low: 20, high: 250}

# ── 2. 指标 ─────────────────────────────────────────────────────────────
metrics:
  - "fidelity.global"
  - "fidelity.marginal.tails"
  - "fidelity.marginal.scales"
  - "fidelity.marginal.coverage"
  - "fidelity.conditional"
  - "utility.tstr"
  - "utility.log_loss"
  - "privacy.dataset_based.attacks"
  - "privacy.dataset_based.syntactic"
  - "privacy.dataset_based.empirical_similarity"

# ── 3. 可复现性 ────────────────────────────────────────────────────────
reproducibility:
  seed: 42

# ── 4. 校准 ────────────────────────────────────────────────────────────
calibration:
  n_iterations: 10
  sample_percentage: 100.0
  n_jobs: 1

# ── 5. 评估 ────────────────────────────────────────────────────────────
evaluation:
  n_runs: 1

# ── 6. 聚合（可选） ────────────────────────────────────────────────────
aggregation:
  risk_aversion: 3
  weights:
    utility: 2              # 效用在总分中计两倍权重

# ── 7. 报告 ────────────────────────────────────────────────────────────
report:
  formats: ["json", "md"]
  output_dir: "reports/run_cardio"
```

## 各部分

| 部分 | 必需 | 控制内容 |
|---|---|---|
| `data` | 是 | 路径、分隔符、目标列、模式、领域规则。必须有 `real` 和 `synthetic`。对于 `metis calibrate` 和基准测试，`synthetic` 可以是 `"None"`。 |
| `metrics` | 是 | 指标 id 或分类体系简写 |
| `reproducibility` | 否 | `seed`（默认 42） |
| `calibration` | 否 | 开启校准。没有这一部分时，分数经过协调但未经校准。 |
| `evaluation` | 否 | 运行次数、种子覆盖、效用选项、各指标参数 |
| `aggregation` | 否 | 风险厌恶系数 λ 和节点权重 |
| `report` | 否 | 格式和输出目录。没有这一部分时不写报告（多次运行仍会保存每次运行的文件）。 |
| `benchmark` | 否 | 要比较的生成器（见[基准测试](../guides/benchmark.md)） |

METIS 会对它不读取的键发出警告，例如拼错的 `calibraton`。警告类型是 `UnknownConfigKeyWarning`。使用 `Evaluator(strict_config=True)` 时则会报错。

## 选择指标

`metrics` 中的每一项可以是指标 id（`fidelity.ks`），也可以是简写，展开为某个分类体系节点下的全部指标：

| 条目 | 展开为 |
|---|---|
| `fidelity` | 全部保真度指标 |
| `fidelity.marginal` | `tails`、`scales` 和 `coverage` 下的 18 个指标 |
| `fidelity.marginal.tails` | 7 个尾部指标 |
| `fidelity.ks` | 仅该指标 |

未知的 id 会以 `ConfigError` 终止运行。

!!! note "为什么示例配置只用 `utility.tstr` 和 `utility.log_loss`"
    `metis/configs/` 中的配置把效用衡量为合成数据替代真实训练数据的能力，这正是 TSTR 所衡量的。TTS、TRTS 和 TTRS 衡量的是别的东西。TTS 和 TRTS 衡量合成表本身有多容易学习。TTRS 混合真实和合成的训练行，因此一张毫无用处的合成表也能得到高分。`utility.log_loss` 用 log-loss 给同样的 TSTR 模型打分：在含噪标签上训练的模型仍可能把真实行排序得很好，但对其预测并不确定。

!!! warning "简写 `privacy`"
    `privacy` 也会展开出 `privacy.differential_privacy`。该指标需要声明 ε（`evaluation.metric_params`），或者由生成器报告 ε。两者都没有时，它的值为 NaN 并附带错误。因此示例配置列出的是 `privacy.dataset_based.*` 的三个子类别。

## 各指标参数

任何指标的构造函数参数都写在 `evaluation.metric_params` 中。它们会按指标的签名检查，未知参数会让该指标失败，并给出明确的错误：

```yaml
evaluation:
  metric_params:
    privacy.k_anonymity: {quasi_identifiers: [age, gender, height], target_k: 5}
    privacy.inference_attack: {sensitive_columns: [cardio]}
    privacy.differential_privacy: {epsilon: 1.0}
```
