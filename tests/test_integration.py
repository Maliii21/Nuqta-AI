"""Synthetic end-to-end integration tests."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from src.alignment import load_aligned_data

from src.pipeline import (
    METHODS,
    run_calibration_pipeline,
    load_all_models,
    predict_all_methods,
)


def create_synthetic_archives(
    data_dir,
    seed,
    split,
    n_samples=16,
):
    """Simulate classifier and feature extraction exports."""

    rng = np.random.default_rng(
        seed if split == "calibration" else seed + 1
    )

    conditions = [("clean", 0)]

    corruptions = [
        "gaussian_blur",
        "gaussian_noise",
    ]

    if split == "test":
        corruptions.append("low_contrast")

    for corruption in corruptions:
        for severity in (1, 2, 3):
            conditions.append(
                (corruption, severity)
            )

    sample_ids = []
    corruption_names = []
    severity_values = []
    labels = []

    original_labels = rng.integers(
        0, 28, size=n_samples
    )

    for corruption, severity in conditions:

        for index in range(n_samples):

            sample_ids.append(
                f"{split}_{index:04d}"
            )

            corruption_names.append(corruption)
            severity_values.append(severity)

            labels.append(
                original_labels[index]
            )

    sample_ids = np.asarray(sample_ids)

    corruption_names = np.asarray(
        corruption_names
    )

    severity_values = np.asarray(
        severity_values,
        dtype=np.int64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    total_rows = len(sample_ids)

    logits = rng.normal(
        size=(total_rows, 28)
    ).astype(np.float32)

    # Simulate classifier confidence.
    logits *= 3.0

    logits[
        np.arange(total_rows), labels
    ] += 2.0

    quality_features = rng.random(
        (total_rows, 3)
    ).astype(np.float32)

    dot_features = rng.random(
        (total_rows, 1)
    ).astype(np.float32)

    logits_dir = (
        data_dir / "logits" / f"seed_{seed}"
    )

    features_dir = (
        data_dir / "features" / f"seed_{seed}"
    )

    logits_dir.mkdir(
        parents=True, exist_ok=True
    )

    features_dir.mkdir(
        parents=True, exist_ok=True
    )

    np.savez_compressed(
        logits_dir / f"{split}.npz",
        sample_ids=sample_ids,
        corruption=corruption_names,
        severity=severity_values,
        logits=logits,
        labels=labels,
    )

    # Deliberately shuffle feature rows to test alignment.
    order = rng.permutation(total_rows)

    np.savez_compressed(
        features_dir / f"{split}.npz",
        sample_ids=sample_ids[order],
        corruption=corruption_names[order],
        severity=severity_values[order],
        quality_features=quality_features[order],
        dot_features=dot_features[order],
        labels=labels[order],
    )

    return {
        "n_rows": total_rows,
        "logits": logits,
        "labels": labels,
        "quality_features": quality_features,
        "dot_features": dot_features,
    }


@pytest.fixture(scope="module")
def synthetic_project(tmp_path_factory):

    root = tmp_path_factory.mktemp(
        "nuqta_integration"
    )

    data_dir = root / "data"
    checkpoint_dir = root / "checkpoints"

    config = {
        "seeds": [42, 123, 2026],

        "dataset": {
            "num_classes": 28,
        },

        "calibration": {
            "hidden_dim": 32,
            "min_temperature": 0.0001,
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 0.001,
        },

        "paths": {
            "data": str(data_dir),
            "checkpoints": str(checkpoint_dir),
        },
    }

    config_path = root / "config.yaml"

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(config, file)

    calibration = create_synthetic_archives(
        data_dir,
        seed=42,
        split="calibration",
    )

    test = create_synthetic_archives(
        data_dir,
        seed=42,
        split="test",
    )

    result = run_calibration_pipeline(
        config_path=config_path,
        seed=42,
        device="cpu",
    )

    return {
        "root": root,
        "data_dir": data_dir,
        "checkpoint_dir": checkpoint_dir,
        "config_path": config_path,
        "calibration": calibration,
        "test": test,
        "result": result,
    }


def test_end_to_end_pipeline(synthetic_project):

    result = synthetic_project["result"]

    assert result["seed"] == 42
    assert result["split"] == "test"

    assert set(
        result["predictions"]
    ) == set(METHODS)

    assert set(
        result["training_logs"]
    ) == set(METHODS[1:])

    assert len(result["sample_ids"]) == 160
    assert result["labels"].shape == (160,)


def test_all_corruption_conditions(
    synthetic_project,
):

    result = synthetic_project["result"]

    actual = set(zip(
        result["corruption"].tolist(),
        result["severity"].tolist(),
    ))

    expected = {("clean", 0)}

    for corruption in (
        "gaussian_blur",
        "gaussian_noise",
        "low_contrast",
    ):

        for severity in (1, 2, 3):
            expected.add(
                (corruption, severity)
            )

    assert actual == expected

    for corruption, severity in expected:

        mask = (
            (result["corruption"] == corruption)
            & (result["severity"] == severity)
        )

        assert mask.sum() == 16


def test_shuffled_features_are_aligned(
    synthetic_project,
):

    aligned = load_aligned_data(
        synthetic_project["data_dir"],
        seed=42,
        split="test",
    )

    expected = synthetic_project["test"]

    np.testing.assert_array_equal(
        aligned["quality_features"].numpy(),
        expected["quality_features"],
    )

    np.testing.assert_array_equal(
        aligned["dot_features"].numpy(),
        expected["dot_features"],
    )

    np.testing.assert_array_equal(
        aligned["logits"].numpy(),
        expected["logits"],
    )

    np.testing.assert_array_equal(
        aligned["labels"].numpy(),
        expected["labels"],
    )


def test_end_to_end_probability_validity(
    synthetic_project,
):

    predictions = (
        synthetic_project["result"]["predictions"]
    )

    for probabilities in predictions.values():

        assert probabilities.shape == (160, 28)

        assert torch.isfinite(
            probabilities
        ).all()

        assert torch.all(
            probabilities >= 0
        )

        assert torch.all(
            probabilities <= 1
        )

        assert torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(160),
            atol=1e-6,
        )


def test_end_to_end_prediction_preservation(
    synthetic_project,
):

    logits = torch.from_numpy(
        synthetic_project["test"]["logits"]
    )

    original_classes = logits.argmax(dim=1)

    predictions = (
        synthetic_project["result"]["predictions"]
    )

    for probabilities in predictions.values():

        assert torch.equal(
            probabilities.argmax(dim=1),
            original_classes,
        )


def test_end_to_end_checkpoints(
    synthetic_project,
):

    checkpoint_dir = (
        synthetic_project["checkpoint_dir"]
        / "seed_42"
    )

    expected = {
        f"{method}.pt"
        for method in METHODS[1:]
    }

    actual = {
        path.name
        for path in checkpoint_dir.glob("*.pt")
    }

    assert actual == expected


def test_checkpoint_inference_consistency(
    synthetic_project,
):

    models = load_all_models(
        synthetic_project["checkpoint_dir"],
        seed=42,
        device="cpu",
    )

    test_data = load_aligned_data(
        synthetic_project["data_dir"],
        seed=42,
        split="test",
    )

    restored_predictions = predict_all_methods(
        models,
        test_data,
    )

    original_predictions = (
        synthetic_project["result"]["predictions"]
    )

    for method in METHODS:

        assert torch.allclose(
            restored_predictions[method],
            original_predictions[method],
        )


def test_calibration_excludes_low_contrast(
    synthetic_project,
):

    calibration_data = load_aligned_data(
        synthetic_project["data_dir"],
        seed=42,
        split="calibration",
    )

    test_data = load_aligned_data(
        synthetic_project["data_dir"],
        seed=42,
        split="test",
    )

    assert len(
        calibration_data["sample_ids"]
    ) == 112

    assert "low_contrast" not in set(
        calibration_data["corruption"]
    )

    assert "low_contrast" in set(
        test_data["corruption"]
    )

    assert set(
        calibration_data["sample_ids"]
    ).isdisjoint(
        set(test_data["sample_ids"])
    )


def test_pipeline_rejects_overlapping_samples(
    tmp_path,
):

    data_dir = tmp_path / "data"

    create_synthetic_archives(
        data_dir,
        seed=42,
        split="calibration",
    )

    create_synthetic_archives(
        data_dir,
        seed=42,
        split="test",
    )

    # Simulate leakage across calibration and test.
    for folder in ("logits", "features"):

        path = (
            data_dir
            / folder
            / "seed_42"
            / "test.npz"
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as archive:

            contents = {
                key: archive[key]
                for key in archive.files
            }

        contents["sample_ids"] = np.asarray([
            sid.replace(
                "test_", "calibration_"
            )
            for sid in contents["sample_ids"]
        ])

        np.savez_compressed(
            path,
            **contents,
        )

    checkpoint_dir = tmp_path / "checkpoints"

    config = {
        "seeds": [42],

        "dataset": {
            "num_classes": 28,
        },

        "calibration": {
            "hidden_dim": 32,
            "min_temperature": 0.0001,
            "epochs": 3,
            "batch_size": 32,
            "learning_rate": 0.001,
        },

        "paths": {
            "data": str(data_dir),
            "checkpoints": str(checkpoint_dir),
        },
    }

    config_path = tmp_path / "config.yaml"

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as file:

        yaml.safe_dump(config, file)

    with pytest.raises(
        ValueError,
        match="Data leakage",
    ):

        run_calibration_pipeline(
            config_path=config_path,
            seed=42,
            device="cpu",
        )

    assert not checkpoint_dir.exists()


def test_end_to_end_scaled_logits(
    synthetic_project,
):
    result = synthetic_project["result"]

    predictions = result["predictions"]
    scaled_logits = result["scaled_logits"]
    labels = result["labels"]

    original_logits = torch.from_numpy(
        synthetic_project["test"]["logits"]
    )

    original_classes = original_logits.argmax(dim=1)

    assert set(scaled_logits) == set(METHODS)

    assert torch.equal(
        scaled_logits["uncalibrated"],
        original_logits,
    )

    for method in METHODS:

        logits = scaled_logits[method]

        assert logits.shape == (160, 28)
        assert logits.dtype == torch.float32
        assert logits.device.type == "cpu"
        assert torch.isfinite(logits).all()
        assert not logits.requires_grad

        torch.testing.assert_close(
            F.softmax(logits, dim=-1),
            predictions[method],
            atol=1e-6,
            rtol=1e-6,
        )

        assert torch.equal(
            logits.argmax(dim=1),
            original_classes,
        )

        nll = F.cross_entropy(
            logits,
            labels,
        )

        assert torch.isfinite(nll)
        assert nll.item() >= 0.0


def test_checkpoint_scaled_logits_consistency(
    synthetic_project,
):
    models = load_all_models(
        synthetic_project["checkpoint_dir"],
        seed=42,
        device="cpu",
    )

    test_data = load_aligned_data(
        synthetic_project["data_dir"],
        seed=42,
        split="test",
    )

    restored_predictions, restored_logits = (
        predict_all_methods(
            models,
            test_data,
            return_logits=True,
        )
    )

    result = synthetic_project["result"]

    for method in METHODS:

        torch.testing.assert_close(
            restored_logits[method],
            result["scaled_logits"][method],
            atol=1e-6,
            rtol=1e-6,
        )

        torch.testing.assert_close(
            restored_predictions[method],
            result["predictions"][method],
            atol=1e-6,
            rtol=1e-6,
        )

        restored_nll = F.cross_entropy(
            restored_logits[method],
            result["labels"],
        )

        original_nll = F.cross_entropy(
            result["scaled_logits"][method],
            result["labels"],
        )

        torch.testing.assert_close(
            restored_nll,
            original_nll,
            atol=1e-6,
            rtol=1e-6,
        )
