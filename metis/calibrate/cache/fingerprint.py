"""Data and configuration fingerprinting for calibration cache validation."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from metis.shared.normalization import METRIC_NORMALIZATION_MAP

# Cache-format versions.  Bounds calibrated under an older version are not
# comparable with the current metrics, so a version change invalidates the cache.
# 3: absolute fidelity scale, hierarchical aggregation, relative privacy.
# 4: utility without Optuna, on an absolute scale.
# 5: per-metric bounds (fidelity: unseen real sample / noise; privacy: unseen
#    real sample / exact copy, with a holdout; utility not calibrated).
# 6: t_closeness with the EMD of Li et al. (ordered distance for numeric and
#    ordinal sensitive columns).
# 7: privacy control = holdout against the same synthetic table;
#    mia/record_linkage/inference_attack audited on the tail (ε); dcr and nnaa
#    use the holdout as control.
# 8: the calibration decides once per table whether utility applies
#    (20 half samples; ``utility_signal``).
# 9: the per-table measurement also fixes the utility anchors.
# 10: privacy uses the categorical vocabulary of every compared table
#     (near-unique columns brought the synthetic table close to the holdout).
# 11: Theil's U in both directions of each pair.
# 12: classification utility scored with the macro one-vs-rest ROC AUC.
# 13: bias-corrected Cramér's V, ω² and dCor; energy as the H coefficient;
#     utility requires a holdout; differential-privacy δ as a condition.
# 14: 60/20/20 split, real and synthetic of the same size, symmetric utility.
# 15: privacy subcategory ``attacks`` (mia, inference_attack, record_linkage).
# 16: four column types (discrete with an ``__lvl`` shadow column).
# 17: discrete columns without a shadow; the domain is a rule of the constraints axis.
# 18: utility applies when the TTR gain exceeds 3 times its noise (was 5).
# 19: fidelity.discriminator (``detection`` category) and utility.log_loss with
#     their own signal and anchors.
# 20: calibration split = benchmark split.
# 21: attacks also try partial exact matches.
CALIBRATION_CACHE_SCHEMA_VERSION = 21


def compute_data_fingerprint(df: pd.DataFrame, sample_size: int | None = None) -> str:
    """
    Generate deterministic hash of DataFrame content.

    Uses a three-component hash:
    1. Column names hash, in order (structure validation)
    2. Full content hash via :func:`pandas.util.hash_pandas_object` over
       every row — this defends against cache poisoning by datasets that
       differ only in non-sampled rows.
    3. Shape hash (dimensions validation)

    Args:
        df: DataFrame to fingerprint
        sample_size: Deprecated and ignored; kept for backward compatibility
            with call sites that pass it positionally. The fingerprint is
            always computed over the full DataFrame.

    Returns:
        Composite fingerprint string: "{columns_hash}_{content_hash}_{shape_hash}"
        — each component is a 32-char (128-bit) prefix of SHA-256, enough
        to resist collision attacks while keeping cache filenames inside
        OS path-length limits (notably Windows MAX_PATH).
    """
    del sample_size  # accepted for backwards-compat, not used

    # Component 1: Column structure hash, in column order (sorted names made
    # two tables with swapped column names collide).
    columns_str = "|".join(map(str, df.columns))
    columns_hash = hashlib.sha256(columns_str.encode()).hexdigest()[:32]

    # Component 2: Full content hash. ``hash_pandas_object`` is row-wise
    # deterministic and tolerant of mixed dtypes; fall back to CSV bytes
    # only if it cannot handle a column type.
    try:
        content_bytes = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    except (TypeError, ValueError):
        content_bytes = df.to_csv(index=False).encode()

    content_hash = hashlib.sha256(content_bytes).hexdigest()[:32]

    # Component 3: Shape hash
    shape_str = f"{df.shape[0]}x{df.shape[1]}"
    shape_hash = hashlib.sha256(shape_str.encode()).hexdigest()[:32]

    return f"{columns_hash}_{content_hash}_{shape_hash}"


def compute_config_fingerprint(config_path: str | Path | Mapping[str, Any]) -> str:
    """
    Generate hash of metric configuration.

    *config_path* is the YAML file or the config mapping itself; a mapping
    loaded from a file has the file's fingerprint.

    Only hashes the parts of config that affect calibration:
    - evaluation.metric_ids: Which metrics are computed
    - data.task_type: Classification vs regression
    - data.schema: Column definitions
    - normalization mapping: How raw metric values are oriented/scaled
    - when set: data.target, evaluation.metric_params,
      evaluation.ml_efficiency_config, aggregation.weights and
      aggregation.risk_aversion (they change metric values or family scores)

    Args:
        config_path: Path to YAML configuration file, or the config dict

    Returns:
        SHA256 hash (first 32 chars) of relevant config sections

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config is malformed
    """
    if isinstance(config_path, Mapping):
        config = dict(config_path)
    else:
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with config_file.open(encoding="utf-8") as f:
            config = yaml.safe_load(f)

    normalization_signature = {
        metric_id: getattr(normalization_type, "value", str(normalization_type))
        for metric_id, normalization_type in sorted(METRIC_NORMALIZATION_MAP.items())
    }

    # Extract only calibration-relevant parts
    # Support new top-level 'metrics' list and legacy 'evaluation.metric_ids'
    metric_ids = config.get("metrics") or config.get("evaluation", {}).get("metric_ids", [])
    relevant_config: dict[str, Any] = {
        "cache_schema_version": CALIBRATION_CACHE_SCHEMA_VERSION,
        "metric_ids": sorted(metric_ids),
        "normalization_signature": normalization_signature,
        "task_type": config.get("data", {}).get("task_type"),
        "schema": config.get("data", {}).get("schema"),
    }
    # Settings that change metric values or family scores, hence the bounds.
    # Added only when set, so the key of a config without them is unchanged.
    data_cfg = config.get("data") or {}
    eval_cfg = config.get("evaluation") or {}
    agg_cfg = config.get("aggregation") or {}
    optional = {
        "target": data_cfg.get("target"),
        "metric_params": {k: v for k, v in (eval_cfg.get("metric_params") or {}).items() if v},
        "ml_efficiency_config": eval_cfg.get("ml_efficiency_config"),
        "aggregation_weights": agg_cfg.get("weights"),
        "risk_aversion": agg_cfg.get("risk_aversion"),
        # The split the calibration uses: its own or, without it, the benchmark's
        # (``metis.shared.splits.split_fractions``).
        "calibration_split": (config.get("calibration") or {}).get("split")
        or (config.get("benchmark") or {}).get("split"),
    }
    relevant_config.update({k: v for k, v in optional.items() if v not in (None, {}, [])})

    # Create deterministic JSON representation
    config_str = json.dumps(relevant_config, sort_keys=True, indent=None)

    return hashlib.sha256(config_str.encode()).hexdigest()[:32]


def generate_cache_key(
    data_fingerprint: str,
    config_fingerprint: str,
    n_iterations: int,
    sample_size: int,
    base_seed: int,
) -> str:
    """
    Generate unique cache key for calibration results.

    Cache key format: calibration_{data_fp}_{config_fp}_{params_hash}

    Args:
        data_fingerprint: Fingerprint of input data
        config_fingerprint: Fingerprint of config
        n_iterations: Number of calibration iterations
        sample_size: Sample size per iteration
        base_seed: Base random seed

    Returns:
        Unique cache key string

    Examples:
        >>> key = generate_cache_key("abc123def456", "xyz789", 12, 750, 42)
        >>> key.startswith("calibration_")
        True
    """
    params_str = f"{n_iterations}_{sample_size}_{base_seed}"
    params_hash = hashlib.sha256(params_str.encode()).hexdigest()[:16]

    return f"calibration_{data_fingerprint}_{config_fingerprint}_{params_hash}"
