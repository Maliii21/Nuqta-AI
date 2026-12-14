"""Shared deterministic image corruptions (issue #5).

Menna's logits export and Catherine's feature export must both import this module,
so the classifier and the features see identical pixels.
"""

import hashlib
import json

import cv2
import numpy as np

# Single parameter registry. Do not redefine these values anywhere else.
SEVERITY = {
    "gaussian_blur": {1: 0.5, 2: 1.0, 3: 1.5},     # sigma
    "gaussian_noise": {1: 0.05, 2: 0.10, 3: 0.20},  # noise std
    "low_contrast": {1: 0.75, 2: 0.50, 3: 0.25},    # contrast factor
}


def to_image_2d(image) -> np.ndarray:
    """Validate a [1,32,32] or [32,32] image in [0,1]; return a float32 [32,32] copy."""
    if hasattr(image, "detach"):  # torch tensor
        image = image.detach().cpu().numpy()
    array = np.asarray(image)
    if array.shape == (1, 32, 32):
        array = array[0]
    if array.shape != (32, 32):
        raise ValueError(f"Expected shape [1,32,32] or [32,32], got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"Expected a floating-point image, got {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("Image contains non-finite values")
    if array.min() < 0 or array.max() > 1:
        raise ValueError("Pixel values must be within [0, 1]")
    return np.array(array, dtype=np.float32, order="C", copy=True)


def derive_corruption_seed(experiment_seed, sample_id, corruption, severity) -> int:
    key = json.dumps(
        [int(experiment_seed), str(sample_id), str(corruption), int(severity)],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], byteorder="little")


def get_corruption_conditions(split: str) -> list[tuple[str, int]]:
    if split not in ("calibration", "test"):
        raise ValueError(f"Unsupported split: {split!r} (use 'calibration' or 'test')")
    names = ["gaussian_blur", "gaussian_noise"]
    if split == "test":
        names.append("low_contrast")  # unseen during calibration
    return [("clean", 0)] + [(name, s) for name in names for s in (1, 2, 3)]


def apply_corruption(image, corruption, severity, experiment_seed, sample_id) -> np.ndarray:
    """Return a new float32 [1,32,32] image in [0,1]. The input is not modified."""
    x = to_image_2d(image)
    if corruption == "clean":
        if severity != 0:
            raise ValueError("Clean images accept severity 0 only")
        return x[None]
    if corruption not in SEVERITY:
        raise ValueError(f"Unknown corruption: {corruption!r}")
    if severity not in SEVERITY[corruption]:
        raise ValueError(f"Severity must be 1, 2 or 3, got {severity!r}")
    value = SEVERITY[corruption][severity]

    if corruption == "gaussian_blur":
        out = cv2.GaussianBlur(
            x, ksize=(0, 0), sigmaX=value, sigmaY=value,
            borderType=cv2.BORDER_REFLECT_101,
        )
    elif corruption == "gaussian_noise":
        if not str(sample_id):
            raise ValueError("A stable sample_id is required for noise")
        rng = np.random.default_rng(
            derive_corruption_seed(experiment_seed, sample_id, corruption, severity)
        )
        out = x + rng.normal(0.0, value, size=x.shape).astype(np.float32)
    else:  # low_contrast
        mean = np.float32(x.mean(dtype=np.float64))
        out = mean + np.float32(value) * (x - mean)

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)[None]


def image_fingerprint(image) -> str:
    """SHA-256 of the float32 pixel bytes, for cross-machine comparison."""
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()
