"""Configuration and reproducibility metadata for the synthetic runner."""

import hashlib
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path

from azlingua.data.loader import PROJECT_ROOT
from azlingua.training.tuning import MODELS, NGRAMS

DEFAULT_CONFIG = PROJECT_ROOT / "configs/synthetic_experiment.json"


def require_keys(mapping, keys, section):
    if not isinstance(mapping, dict) or set(mapping) != set(keys):
        raise ValueError(f"Unexpected or missing keys in {section}")


def validate_config(config):
    require_keys(config, ("seed", "n_splits", "ngrams", "parameters"), "config")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    # The two smallest classes each have three independent training groups.
    if type(config["n_splits"]) is not int or config["n_splits"] not in (2, 3):
        raise ValueError("n_splits must be 2 or 3 for this fixture")
    require_keys(config["ngrams"], NGRAMS, "ngrams")
    for rep, ranges in config["ngrams"].items():
        if not isinstance(ranges, list) or not ranges:
            raise ValueError(f"Empty or invalid ngrams for {rep}")
        for pair in ranges:
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(n) is not int for n in pair) or not 1 <= pair[0] <= pair[1]):
                raise ValueError(f"Invalid ngram range for {rep}")
        if len(set(map(tuple, ranges))) != len(ranges):
            raise ValueError(f"Repeated ngram range for {rep}")
    require_keys(config["parameters"], MODELS, "parameters")
    for name, (_, defaults) in MODELS.items():
        grid = config["parameters"][name]
        require_keys(grid, defaults, name)
        for key, values in grid.items():
            if (not isinstance(values, list) or not values
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                           for v in values) or len(set(values)) != len(values)):
                raise ValueError(f"Invalid values for {name}.{key}")
    return config


def load_config(path: Path = DEFAULT_CONFIG):
    return validate_config(json.loads(Path(path).read_text(encoding="utf-8-sig")))


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def reproducibility(config, train, validation):
    data = {
        name: frame.reset_index().to_dict(orient="records")
        for name, frame in (("train", train), ("validation", validation))
    }
    return {
        "config": config,
        "config_sha256": fingerprint(config),
        "data_sha256": fingerprint(data),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("scikit-learn", "numpy", "pandas", "scipy", "emoji")},
    }
