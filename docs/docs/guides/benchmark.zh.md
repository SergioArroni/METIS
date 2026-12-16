# 生成器基准测试

基准测试在同一张真实表上训练多个生成器，用 METIS 在多个种子下评估每个生成器，再用统计检验给它们排名。代码在 `metis.sota_models` 中。没有对应的 CLI 子命令，需要从 Python 运行。

生成器需要 `benchmark` extra：

```bash
pip install "metis-val[benchmark]"
```

## 一次基准测试如何运行

对每个种子（`reproducibility.seed`、`+1`、…，共 `n_runs` 个种子）：

1. **划分。** 真实表（只保留模式中的列，去掉 `id` 列）被划分为**训练集 / 留出集 / 未见集**。默认比例为 60/20/20，分类任务按目标列分层。同一个种子下所有生成器使用相同的划分。
2. **训练。** 每个生成器在训练集上拟合，并使用声明的类型：nominal、带层级的 ordinal、continuous 和 discrete。日期按秒训练，之后再转换回日期。
3. **生成。** 每个生成器生成 `len(unseen) × sample_ratio` 行。`real_data` 直接返回未见集的行。
4. **评估。** 每张合成表都以训练集为参照、配合留出集进行评估。流程与 `metis evaluate` 相同。

如果配置中有 `calibration` 部分，会在循环开始前**在整张真实表上计算一次**边界（或从缓存加载），所有评估都使用这组边界。校准自身的划分不会复用基准测试的种子。

## 配置

基准测试读取与评估相同的 YAML，另外加一个 `benchmark` 部分（基于 `metis/configs/config_cardio.yaml`）：

```yaml
data:
  real: "data/real/cardio_train.csv"
  synthetic: "None"
  target: "cardio"
  task_type: "classification"
  schema: { ... }

metrics: [ ... ]

reproducibility:
  seed: 42

calibration:
  n_iterations: 10

benchmark:
  enabled: true
  output_dir: "metis/sota_models/results/benchmark_cardio"   # 必填
  n_runs: 5                     # 种子 42..46（默认 3）
  sample_ratio: 1.0             # 每行未见数据对应的合成行数（默认 1.0）
  persist_artifacts: true       # 保留合成 CSV（默认 true）
  # split: [0.6, 0.2, 0.2]      # 训练集 / 留出集 / 未见集
  generators:                   # 必填
    - name: "real_data"
      params: {}
    - name: "uniform_noise"
      params: {}
    - name: "bootstrap"
      params: {}
    - name: "smotenc"
      params: {k_neighbors: 5}
    - name: "delete_zero"
      params: {deletion_rate: 0.5}
    - name: "delete_mean"
      params: {deletion_rate: 0.5}
    - name: "gaussian_copula"
      params: {}
    - name: "bn"
      params: {max_parents: 3}
    - name: "cart"
      params: {max_depth: 10, min_samples_split: 10}
    - name: "ctgan"
      params: {epochs: 300, batch_size: 500}
    - name: "tvae"
      params: {epochs: 300, batch_size: 500}
    - name: "dpctgan"
      params: {epsilon: 1.0, epochs: 300, batch_size: 500, sigma: 1.0}
  statistical_test:
    method: "friedman-nemenyi"
    alpha: 0.05
```

## 运行

```python
from metis.sota_models import BenchmarkOrchestrator, BenchmarkReporter

orch = BenchmarkOrchestrator("metis/configs/config_cardio.yaml")
results = orch.run_benchmark()            # 写入 <output_dir>/benchmark_results.json

scores = orch.get_aggregated_scores()     # 每个生成器一行：各维度的均值和标准差

BenchmarkReporter(results, "metis/sota_models/results/benchmark_cardio").generate_reports(
    statistical_test="friedman-nemenyi", alpha=0.05
)
```

!!! note "说明"
    `run_benchmark` 本身不会写出比较报告。需要调用 `BenchmarkReporter.generate_reports`，并传入想用的检验方法和 α。`benchmark.statistical_test` 部分会被读入基准测试设置，但报告器的方法和 α 取自调用参数。

设置 `benchmark.enabled: false` 时 `run_benchmark` 会抛出异常，这样同一个文件可以保留基准测试部分而不执行它。

## 生成器

`GeneratorRegistry.available()` 列出已注册的键（`metis/sota_models/generators/registry.py`）。共有 12 个生成器，外加一个别名：

| 键 | 类型 | 参数（默认值） |
|---|---|---|
| `real_data` | 参照：未见真实数据中的行 | 无 |
| `uniform_noise` | 基线：每列上的均匀噪声 | 无 |
| `bootstrap` | 基线：对训练行随机抽样 | 无 |
| `smotenc` | 基线：SMOTE-NC 插值 | `k_neighbors`（5）。`target_column` 和 `task_type` 从 `data` 中自动填入。 |
| `delete_zero` | 基线：删除部分值并用零填补 | `deletion_rate`（0.1） |
| `delete_mean` | 基线：删除部分值并用均值填补 | `deletion_rate`（0.1） |
| `gaussian_copula` | 基线：高斯 Copula（SDV） | 无 |
| `bn`（别名 `bayesian_network`） | 贝叶斯网络（pgmpy） | `max_parents`（3） |
| `cart` | 顺序 CART 合成器，与 synthpop 中的做法相同 | `max_depth`（None）、`min_samples_split`（10）、`min_samples_leaf`（5） |
| `ctgan` | CTGAN（SDV） | `epochs`（300）、`batch_size`（500） |
| `tvae` | TVAE（SDV） | `epochs`（300）、`batch_size`（500） |
| `dpctgan` | DP-CTGAN（smartnoise-synth） | `epsilon`（1.0）、`epochs`（300）、`batch_size`（500）、`sigma`（1.0） |

每个生成器还会收到 `random_state` = 当前种子。

!!! warning "ADS-GAN"
    `ADSGANGenerator` 已导出但**未注册**，构造它会抛出 `NotImplementedError`。过去它以这个名字训练的其实是 CTGAN。请显式使用 `ctgan`，或注册一个真正的实现。

## 输出

| 文件 | 写入者 | 内容 |
|---|---|---|
| `benchmark_results.json` | `run_benchmark` | 每个生成器 × 种子：聚合结果、指标值和合成 CSV 的路径 |
| `synthetic_artifacts/<timestamp>/<dataset>/<generator>_seed<seed>.csv` | `run_benchmark` | `persist_artifacts: true` 时保存的合成表。否则写入临时目录，结束时删除。真实数据的各部分从不写出。 |
| `benchmark_comparison.md` | `BenchmarkReporter` | 摘要、排名和检验结果 |
| `benchmark_comparison.json` | `BenchmarkReporter` | 同样的内容，机器可读格式 |
| `scores_raw.csv` | `BenchmarkReporter` | 每个生成器和种子的分数 |
| `summary_statistics.csv` | `BenchmarkReporter` | 每个生成器的均值和离散程度 |
| `rankings_<dimension>.csv` | `BenchmarkReporter` | 每个生成器的平均排名 |

`metis.sota_models.comparison.reporter.compare_across_datasets` 把多次基准测试的输出合并为 `cross_dataset_comparison.json` 和 `cross_dataset_comparison.md`。

## 统计检验

`get_statistical_test(name, alpha)` 接受：

- `friedman-nemenyi`（也可写 `friedman`、`nemenyi`）：对各生成器做 Friedman 检验，以种子为区组，随后做 Nemenyi 事后两两比较；
- `wilcoxon`：Wilcoxon 符号秩检验，用于比较恰好两个生成器。

## 添加生成器

见[扩展 METIS](extending.md#add-a-generator)。
