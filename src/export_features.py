"""Generate and validate feature caches (issue #6).

python -m src.export_features --config configs/default.yaml --seed 42 --split test
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.corruptions import apply_corruption, get_corruption_conditions, image_fingerprint
from src.features import extract_all_features

SEEDS = (42, 123, 2026)


def load_split(data_dir, seed, split):
    """Menna's shared loader (PR #12). Imported late so tests run without it."""
    from src.dataset import load_ahcd_split
    return load_ahcd_split(data_dir, seed, split)


def validate_feature_archive(data: dict, expected_ids, split: str) -> None:
    """Raise ValueError unless the archive is the complete sample x condition grid."""
    keys = ("sample_ids", "quality_features", "dot_features", "corruption", "severity")
    missing = [k for k in keys if k not in data]
    if missing:
        raise ValueError(f"Missing keys: {missing}")
    n = len(data["sample_ids"])
    if any(len(data[k]) != n for k in keys):
        raise ValueError("Arrays have different lengths")
    for name, width in (("quality_features", 3), ("dot_features", 1)):
        values = data[name]
        if values.shape != (n, width) or values.dtype != np.float32:
            raise ValueError(f"{name} must be float32 [N,{width}]")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must be finite and non-negative")
    if (data["dot_features"] > 1).any():
        raise ValueError("dot_features must be within [0, 1]")
    if data["sample_ids"].dtype.kind != "U" or data["corruption"].dtype.kind != "U":
        raise ValueError("Identifiers must be Unicode arrays")
    if data["severity"].dtype.kind not in "iu":
        raise ValueError("severity must be an integer array")
    rows = list(zip(data["sample_ids"].tolist(), data["corruption"].tolist(),
                    data["severity"].tolist()))
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate sample-condition rows")
    grid = {(sid, c, s) for sid in expected_ids for c, s in get_corruption_conditions(split)}
    if set(rows) != grid:
        raise ValueError(
            f"Grid mismatch: {len(grid - set(rows))} missing, {len(set(rows) - grid)} unexpected")


def export_features(config_path, seed, split) -> Path:
    if seed not in SEEDS:
        raise ValueError(f"Unsupported seed: {seed}")
    conditions = get_corruption_conditions(split)
    with open(config_path, encoding="utf-8") as stream:
        data_dir = Path(yaml.safe_load(stream)["paths"]["data"])

    ids, expected_ids, labels, corruptions, severities = [], [], [], [], []
    quality, dots, hashes = [], [], []
    for item in load_split(data_dir, seed, split):
        sid = item["sample_id"]
        expected_ids.append(sid)
        for corruption, severity in conditions:
            observed = apply_corruption(item["image"], corruption, severity, seed, sid)
            features = extract_all_features(observed)
            ids.append(sid)
            labels.append(int(item["label"]))
            corruptions.append(corruption)
            severities.append(severity)
            quality.append(features["quality_features"])
            dots.append(features["dot_features"])
            hashes.append(image_fingerprint(observed))

    archive = {
        "sample_ids": np.asarray(ids, dtype=str),
        "quality_features": np.asarray(quality, dtype=np.float32),
        "dot_features": np.asarray(dots, dtype=np.float32),
        "corruption": np.asarray(corruptions, dtype=str),
        "severity": np.asarray(severities, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.int64),
        "image_sha256": np.asarray(hashes, dtype=str),  # compare with logits export
    }
    validate_feature_archive(archive, expected_ids, split)

    path = data_dir / "features" / f"seed_{seed}" / f"{split}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{split}.tmp.npz")
    np.savez_compressed(temporary, **archive)
    temporary.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--split", required=True, choices=("calibration", "test"))
    args = parser.parse_args()
    path = export_features(args.config, args.seed, args.split)
    with np.load(path, allow_pickle=False) as data:
        print(f"OK {path}: {len(data['sample_ids'])} rows")


if __name__ == "__main__":
    main()
