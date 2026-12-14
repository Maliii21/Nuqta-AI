"""Automated training and inference for calibration methods."""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.alignment import load_aligned_data

from src.calibration import (
    TemperatureScaling,
    AdaptiveTemperatureScaling,
    fit_temperature,
    fit_adaptive_temperature,
    save_calibration_model,
    load_calibration_model,
)


METHODS = (
    "uncalibrated",
    "temperature_scaling",
    "adaptive_logits",
    "adaptive_quality",
    "nuqta_ai",
)


ADAPTIVE_FEATURE_DIMS = {
    "adaptive_logits": 0,
    "adaptive_quality": 3,
    "nuqta_ai": 4,
}


def set_random_seed(seed: int) -> None:
    """Set random seeds before model initialization."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(
    path: str | Path = "configs/default.yaml",
) -> dict:
    """Load the shared project configuration."""

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_device(
    device: str = "auto",
) -> torch.device:
    """Select an available execution device."""

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    return torch.device(device)


def get_method_features(
    method: str,
    data: dict,
) -> torch.Tensor | None:
    """Select the correct features for each method."""

    if method in (
        "uncalibrated",
        "temperature_scaling",
        "adaptive_logits",
    ):
        return None

    if method == "adaptive_quality":
        return data["quality_features"]

    if method == "nuqta_ai":
        return data["combined_features"]

    raise ValueError(f"Unknown method: {method}")


def verify_split_separation(
    calibration_data: dict,
    test_data: dict,
) -> None:
    """Reject overlap between original sample IDs."""

    if calibration_data.get("split") != "calibration":
        raise ValueError("Expected calibration split")

    if test_data.get("split") != "test":
        raise ValueError("Expected test split")

    if calibration_data.get("seed") != test_data.get("seed"):
        raise ValueError("Experiment seed mismatch")

    calibration_ids = set(
        calibration_data["sample_ids"].tolist()
    )

    test_ids = set(
        test_data["sample_ids"].tolist()
    )

    overlap = calibration_ids & test_ids

    if overlap:
        raise ValueError(
            f"Data leakage: {len(overlap)} "
            "overlapping original sample IDs"
        )


def fit_all_methods(
    calibration_data: dict,
    config: dict,
    seed: int,
    device: str = "auto",
) -> tuple[dict, dict]:
    """Fit all trainable methods on calibration data."""

    if calibration_data.get("split") != "calibration":
        raise ValueError(
            "Training requires calibration data"
        )

    if calibration_data.get("seed") != seed:
        raise ValueError("Experiment seed mismatch")

    if np.any(
        calibration_data["corruption"] == "low_contrast"
    ):
        raise ValueError(
            "Unseen corruption in calibration data"
        )

    device = resolve_device(device)

    settings = config["calibration"]

    logits = calibration_data["logits"].to(device)
    labels = calibration_data["labels"].to(device)

    num_classes = logits.shape[1]

    models = {}
    training_logs = {}

    # Global Temperature Scaling
    set_random_seed(seed)

    global_model = TemperatureScaling(
        min_temperature=settings["min_temperature"]
    ).to(device)

    training_logs["temperature_scaling"] = (
        fit_temperature(
            global_model,
            logits,
            labels,
            learning_rate=0.01,
            max_iter=100,
        )
    )

    models["temperature_scaling"] = global_model

    # Adaptive calibration methods
    for method, feature_dim in (
        ADAPTIVE_FEATURE_DIMS.items()
    ):

        set_random_seed(seed)

        model = AdaptiveTemperatureScaling(
            num_classes=num_classes,
            feature_dim=feature_dim,
            hidden_dim=settings["hidden_dim"],
            min_temperature=settings["min_temperature"],
        ).to(device)

        features = get_method_features(
            method,
            calibration_data,
        )

        if features is not None:
            features = features.to(device)

        training_logs[method] = (
            fit_adaptive_temperature(
                model=model,
                logits=logits,
                labels=labels,
                features=features,
                epochs=settings["epochs"],
                batch_size=settings["batch_size"],
                learning_rate=settings["learning_rate"],
                seed=seed,
            )
        )

        models[method] = model

    return models, training_logs


def save_all_models(
    models: dict,
    checkpoint_dir: str | Path,
    seed: int,
) -> None:
    """Save all four trainable calibration methods."""

    checkpoint_dir = (
        Path(checkpoint_dir)
        / f"seed_{seed}"
    )

    for method in METHODS[1:]:

        if method not in models:
            raise ValueError(
                f"Missing trained model: {method}"
            )

        save_calibration_model(
            models[method],
            checkpoint_dir / f"{method}.pt",
        )


def load_all_models(
    checkpoint_dir: str | Path,
    seed: int,
    device: str = "cpu",
) -> dict:
    """Load trained calibration checkpoints."""

    checkpoint_dir = (
        Path(checkpoint_dir)
        / f"seed_{seed}"
    )

    return {
        method: load_calibration_model(
            checkpoint_dir / f"{method}.pt",
            device=device,
        )
        for method in METHODS[1:]
    }



@torch.no_grad()
def predict_all_methods(
    models: dict,
    data: dict,
    *,
    return_logits: bool = False,
) -> dict | tuple[dict, dict]:
    """Generate probabilities and optionally return scaled logits.

    The default return value preserves the existing API.
    No calibration models are fitted during inference.
    """

    logits = data["logits"].detach()

    if logits.ndim != 2 or logits.shape[0] == 0:
        raise ValueError("Invalid inference logits shape")

    if logits.shape[1] < 2:
        raise ValueError("Expected at least two classes")

    if not torch.isfinite(logits).all():
        raise ValueError("Inference logits must be finite")

    original_classes = logits.argmax(dim=1).cpu()

    scaled_logits = {
        "uncalibrated": logits.cpu().clone()
    }

    predictions = {
        "uncalibrated": F.softmax(
            logits, dim=-1
        ).cpu()
    }

    for method in METHODS[1:]:

        if method not in models:
            raise ValueError(
                f"Missing calibration model: {method}"
            )

        model = models[method]
        model.eval()

        device = next(model.parameters()).device

        model_logits = logits.to(device)

        features = get_method_features(
            method,
            data,
        )

        if features is not None:
            features = features.to(device)

        if method == "temperature_scaling":
            method_logits = model(model_logits)
        else:
            method_logits = model(
                model_logits,
                features,
            )

        scaled_logits[method] = method_logits.cpu()

        predictions[method] = F.softmax(
            method_logits,
            dim=-1,
        ).cpu()

    # Validate outputs from every method.
    for method in METHODS:

        method_logits = scaled_logits[method]
        probabilities = predictions[method]

        if method_logits.shape != logits.shape:
            raise ValueError(
                f"Invalid scaled logits shape: {method}"
            )

        if not torch.isfinite(method_logits).all():
            raise ValueError(
                f"Non-finite scaled logits: {method}"
            )

        if not torch.equal(
            method_logits.argmax(dim=1),
            original_classes,
        ):
            raise ValueError(
                f"Scaled logits changed predicted classes: {method}"
            )

        if probabilities.shape != logits.shape:
            raise ValueError(
                f"Invalid output shape: {method}"
            )

        if not torch.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite probabilities: {method}"
            )

        if torch.any(probabilities < 0):
            raise ValueError(
                f"Negative probabilities: {method}"
            )

        expected_sums = torch.ones_like(
            probabilities[:, 0]
        )

        if not torch.allclose(
            probabilities.sum(dim=1),
            expected_sums,
            atol=1e-6,
            rtol=0.0,
        ):
            raise ValueError(
                f"Invalid probability sums: {method}"
            )

        if not torch.equal(
            probabilities.argmax(dim=1),
            original_classes,
        ):
            raise ValueError(
                f"Predicted classes changed: {method}"
            )

    if return_logits:
        return predictions, scaled_logits

    return predictions



def run_calibration_pipeline(
    config_path: str | Path = "configs/default.yaml",
    seed: int = 42,
    device: str = "auto",
) -> dict:
    """Run training and independent test inference."""

    config = load_config(config_path)

    if seed not in config["seeds"]:
        raise ValueError("Unsupported experiment seed")

    data_dir = config["paths"]["data"]

    checkpoint_dir = config["paths"]["checkpoints"]

    num_classes = config["dataset"]["num_classes"]

    calibration_data = load_aligned_data(
        data_dir,
        seed=seed,
        split="calibration",
        num_classes=num_classes,
    )

    test_data = load_aligned_data(
        data_dir,
        seed=seed,
        split="test",
        num_classes=num_classes,
    )

    verify_split_separation(
        calibration_data,
        test_data,
    )

    models, training_logs = fit_all_methods(
        calibration_data,
        config,
        seed=seed,
        device=device,
    )

    save_all_models(
        models,
        checkpoint_dir,
        seed,
    )

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    return {
    "seed": seed,
    "split": "test",
    "sample_ids": test_data["sample_ids"],
    "labels": test_data["labels"],
    "corruption": test_data["corruption"],
    "severity": test_data["severity"],
    "predictions": predictions,
    "scaled_logits": scaled_logits,
    "training_logs": training_logs,
    }
