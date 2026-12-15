# 命令行（CLI）

`metis` 命令随包一起安装（`metis = "metis.interface.cli:main"`）。`python -m metis` 与之等价。

```text
metis {evaluate,calibrate,infer-schema,version} ...
```

不带子命令时打印帮助信息。每个子命令都会把日志输出到控制台。

## `metis evaluate`

根据 YAML 配置运行完整流水线。

```bash
metis evaluate --config config.yaml
metis evaluate -c config.yaml
```

| 选项 | 必需 | 说明 |
|---|---|---|
| `--config`, `-c` | 是 | YAML 配置文件的路径 |

当配置中有 `calibration` 节时，它会执行校准（或加载缓存的边界）。它把 `report.formats` 指定的报告写入 `report.output_dir`。输出如下：

```text
Evaluation complete — composite score: <composite>
Warning: <metric id> is <z> sd below another real sample      # 每条校准警告一行
```

成功时退出码为 0。失败时向 stderr 打印 `Error: <message>`，并以 1 退出。

## `metis calibrate`

测量并缓存真实表上每个指标的校准边界。

```bash
metis calibrate --config config.yaml
metis calibrate -c config.yaml -n 20
```

| 选项 | 必需 | 说明 |
|---|---|---|
| `--config`, `-c` | 是 | YAML 配置文件的路径 |
| `--iterations`, `-n` | 否 | 覆盖 `calibration.n_iterations` |

它使用与 `evaluate` 中校准步骤相同的默认值、种子和缓存，因此之后用同一配置运行 `evaluate` 时能找到这些边界。它会打印 `Calibration complete:`，后面跟边界摘要。配置中必须有 `data.synthetic`，但其值可以是 `"None"`。`python -m metis.calibrate --config …` 是它的别名。

## `metis infer-schema`

为一个真实 CSV 生成 schema 草稿。

```bash
metis infer-schema data/real/train.csv
metis infer-schema data/real/train.csv --sep ";" > schema.yaml
```

| 参数 | 必需 | 说明 |
|---|---|---|
| `csv` | 是 | 真实表（CSV）的路径 |
| `--sep` | 否 | CSV 分隔符。默认自动探测。 |

它打印一个 `schema:` 块，每列一行，前面以 YAML 注释的形式写出该列的说明：

```yaml
schema:
  # <column>: <为何判定为该类型，以及存在的疑问>
  <column>: {type: discrete, step: 1.0}
```

使用前请检查结果。有序类型（ordinal）从不会被推断出来。见[类型与模式](../concepts/types-and-schema.md#inferring-a-schema)。

## `metis version`

```bash
metis version
```

打印 `METIS`，后面跟已安装 `metis` 包的版本字符串。

## 基准测试

基准测试没有对应的子命令。请在 Python 中通过 `BenchmarkOrchestrator` 运行（见[基准测试](../guides/benchmark.md)）。
