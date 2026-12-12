"""Align classifier logits and image features."""

from pathlib import Path

import numpy as np
import torch


VALID_CORRUPTIONS = {
    "clean",
    "gaussian_blur",
    "gaussian_noise",
    "low_contrast",
}


def load_npz(path: str | Path) -> dict:
    """Load a numerical archive without pickle."""

    with np.load(path, allow_pickle=False) as data:
        return {
            name: data[name]
            for name in data.files
        }


def build_sample_keys(
    sample_ids: np.ndarray,
    corruption: np.ndarray,
    severity: np.ndarray,
) -> list[tuple[str, str, int]]:
    """Build unique sample-condition identifiers."""

    sample_ids = np.asarray(sample_ids)
    corruption = np.asarray(corruption)
    severity = np.asarray(severity)

    if any(
        array.ndim != 1
        for array in (sample_ids, corruption, severity)
    ):
        raise ValueError(
            "Identifier arrays must be one-dimensional"
        )

    if not (
        len(sample_ids)
        == len(corruption)
        == len(severity)
    ):
        raise ValueError(
            "Identifier arrays have different lengths"
        )

    if len(sample_ids) == 0:
        raise ValueError("Empty sample identifiers")

    if sample_ids.dtype.kind != "U":
        raise ValueError("Sample IDs must be Unicode strings")

    if corruption.dtype.kind != "U":
        raise ValueError("Corruptions must be Unicode strings")

    if severity.dtype.kind not in ("i", "u"):
        raise ValueError("Severity must contain integers")

    keys = []

    for sid, corr, sev in zip(
        sample_ids, corruption, severity
    ):
        sid = str(sid)
        corr = str(corr)
        sev = int(sev)

        if not sid.strip():
            raise ValueError("Empty sample ID")

        if corr not in VALID_CORRUPTIONS:
            raise ValueError(
                f"Unknown corruption: {corr}"
            )

        if corr == "clean" and sev != 0:
            raise ValueError(
                "Clean samples must have severity 0"
            )

        if corr != "clean" and sev not in (1, 2, 3):
            raise ValueError(
                "Invalid corruption severity"
            )

        keys.append((sid, corr, sev))

    if len(set(keys)) != len(keys):
        raise ValueError(
            "Duplicate sample-condition identifiers"
        )

    return keys


def validate_matrix(
    values: np.ndarray,
    rows: int,
    columns: int,
    name: str,
) -> np.ndarray:
    """Validate a shared numerical matrix."""

    values = np.asarray(values)

    if values.shape != (rows, columns):
        raise ValueError(
            f"Invalid {name} shape: {values.shape}. "
            f"Expected {(rows, columns)}"
        )

    if values.dtype != np.float32:
        raise ValueError(
            f"{name} must have dtype float32"
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains non-finite values"
        )

    return values


def align_logits_and_features(
    logits_data: dict,
    features_data: dict,
    num_classes: int = 28,
) -> dict:
    """Align feature rows to classifier logit rows."""

    required_logits = {
        "sample_ids",
        "corruption",
        "severity",
        "logits",
        "labels",
    }

    required_features = {
        "sample_ids",
        "corruption",
        "severity",
        "quality_features",
        "dot_features",
    }

    missing_logits = (
        required_logits - logits_data.keys()
    )

    missing_features = (
        required_features - features_data.keys()
    )

    if missing_logits:
        raise ValueError(
            f"Missing logits fields: {missing_logits}"
        )

    if missing_features:
        raise ValueError(
            f"Missing feature fields: {missing_features}"
        )

    logit_keys = build_sample_keys(
        logits_data["sample_ids"],
        logits_data["corruption"],
        logits_data["severity"],
    )

    feature_keys = build_sample_keys(
        features_data["sample_ids"],
        features_data["corruption"],
        features_data["severity"],
    )

    missing = set(logit_keys) - set(feature_keys)
    extra = set(feature_keys) - set(logit_keys)

    if missing or extra:
        raise ValueError(
            "Sample identifier mismatch: "
            f"{len(missing)} missing, "
            f"{len(extra)} extra"
        )

    feature_index = {
        key: index
        for index, key in enumerate(feature_keys)
    }

    order = np.asarray(
        [feature_index[key] for key in logit_keys],
        dtype=np.int64,
    )

    n_samples = len(logit_keys)

    logits = validate_matrix(
        logits_data["logits"],
        n_samples,
        num_classes,
        "logits",
    )

    quality = validate_matrix(
        features_data["quality_features"],
        n_samples,
        3,
        "quality_features",
    )

    dots = validate_matrix(
        features_data["dot_features"],
        n_samples,
        1,
        "dot_features",
    )

    labels = np.asarray(logits_data["labels"])

    if labels.shape != (n_samples,):
        raise ValueError("Invalid labels shape")

    if labels.dtype != np.int64:
        raise ValueError("Labels must have dtype int64")

    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Invalid class labels")

    if "labels" in features_data:
        feature_labels = np.asarray(
            features_data["labels"]
        )

        if feature_labels.shape != (n_samples,):
            raise ValueError("Invalid feature labels shape")

        if feature_labels.dtype != np.int64:
            raise ValueError(
                "Feature labels must have dtype int64"
            )

        if not np.array_equal(
            labels, feature_labels[order]
        ):
            raise ValueError("Sample label mismatch")

    quality = quality[order]
    dots = dots[order]

    combined = np.concatenate(
        [quality, dots],
        axis=1,
    )

    return {
        "sample_ids": np.asarray(
            logits_data["sample_ids"]
        ).copy(),
        "corruption": np.asarray(
            logits_data["corruption"]
        ).copy(),
        "severity": np.asarray(
            logits_data["severity"]
        ).copy(),
        "logits": torch.from_numpy(logits.copy()),
        "labels": torch.from_numpy(labels.copy()),
        "quality_features": torch.from_numpy(
            quality.copy()
        ),
        "dot_features": torch.from_numpy(
            dots.copy()
        ),
        "combined_features": torch.from_numpy(
            combined.copy()
        ),
    }


def load_aligned_data(
    data_dir: str | Path,
    seed: int,
    split: str,
    num_classes: int = 28,
) -> dict:
    """Load matching logits and feature archives."""

    if seed not in (42, 123, 2026):
        raise ValueError("Unsupported experiment seed")

    if split not in ("calibration", "test"):
        raise ValueError("Unsupported data split")

    data_dir = Path(data_dir)

    logits_path = (
        data_dir
        / "logits"
        / f"seed_{seed}"
        / f"{split}.npz"
    )

    features_path = (
        data_dir
        / "features"
        / f"seed_{seed}"
        / f"{split}.npz"
    )

    aligned = align_logits_and_features(
        load_npz(logits_path),
        load_npz(features_path),
        num_classes=num_classes,
    )

    if split == "calibration":
        if np.any(
            aligned["corruption"] == "low_contrast"
        ):
            raise ValueError(
                "Unseen corruption found in calibration data"
            )

    aligned["seed"] = seed
    aligned["split"] = split

    return aligned
