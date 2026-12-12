import numpy as np
import pytest
import torch

from src.alignment import (
    align_logits_and_features,
    build_sample_keys,
    load_aligned_data,
)


@pytest.fixture
def example_data():

    logits_data = {
        "sample_ids": np.array(["A", "B", "C"]),
        "corruption": np.array(["clean"] * 3),
        "severity": np.array([0, 0, 0]),
        "logits": np.zeros(
            (3, 28), dtype=np.float32
        ),
        "labels": np.array(
            [0, 1, 2], dtype=np.int64
        ),
    }

    features_data = {
        "sample_ids": np.array(["C", "A", "B"]),
        "corruption": np.array(["clean"] * 3),
        "severity": np.array([0, 0, 0]),
        "quality_features": np.array(
            [
                [30, 31, 32],
                [10, 11, 12],
                [20, 21, 22],
            ],
            dtype=np.float32,
        ),
        "dot_features": np.array(
            [[0.3], [0.1], [0.2]],
            dtype=np.float32,
        ),
    }

    return logits_data, features_data


def test_correct_feature_alignment(example_data):

    logits_data, features_data = example_data

    result = align_logits_and_features(
        logits_data, features_data
    )

    expected = torch.tensor([
        [10.0, 11.0, 12.0, 0.1],
        [20.0, 21.0, 22.0, 0.2],
        [30.0, 31.0, 32.0, 0.3],
    ])

    assert torch.allclose(
        result["combined_features"],
        expected,
    )


def test_aligned_tensor_shapes(example_data):

    result = align_logits_and_features(
        *example_data
    )

    assert result["logits"].shape == (3, 28)
    assert result["labels"].shape == (3,)
    assert result["quality_features"].shape == (3, 3)
    assert result["dot_features"].shape == (3, 1)
    assert result["combined_features"].shape == (3, 4)

    assert result["logits"].dtype == torch.float32
    assert result["labels"].dtype == torch.int64


def test_duplicate_identifiers(example_data):

    logits_data, features_data = example_data

    features_data["sample_ids"] = np.array(
        ["A", "A", "C"]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_missing_sample(example_data):

    logits_data, features_data = example_data

    features_data["sample_ids"] = np.array(
        ["A", "B", "D"]
    )

    with pytest.raises(ValueError, match="mismatch"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_invalid_feature_shape(example_data):

    logits_data, features_data = example_data

    features_data["quality_features"] = np.zeros(
        (3, 2), dtype=np.float32
    )

    with pytest.raises(ValueError, match="shape"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_nonfinite_features(example_data):

    logits_data, features_data = example_data

    features_data["quality_features"][0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_invalid_labels(example_data):

    logits_data, features_data = example_data

    logits_data["labels"][0] = 28

    with pytest.raises(ValueError, match="labels"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_same_image_different_corruptions():

    keys = build_sample_keys(
        np.array(["A", "A", "A"]),
        np.array([
            "clean",
            "gaussian_blur",
            "gaussian_noise",
        ]),
        np.array([0, 1, 1]),
    )

    assert len(keys) == 3
    assert len(set(keys)) == 3


def test_invalid_clean_severity():

    with pytest.raises(ValueError, match="severity"):
        build_sample_keys(
            np.array(["A"]),
            np.array(["clean"]),
            np.array([2]),
        )


def test_missing_required_field(example_data):

    logits_data, features_data = example_data

    del features_data["dot_features"]

    with pytest.raises(ValueError, match="Missing"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_label_mismatch(example_data):

    logits_data, features_data = example_data

    features_data["labels"] = np.array(
        [0, 1, 2], dtype=np.int64
    )

    with pytest.raises(ValueError, match="label mismatch"):
        align_logits_and_features(
            logits_data, features_data
        )


def test_load_aligned_archives(
    tmp_path, example_data
):

    logits_data, features_data = example_data

    logits_dir = tmp_path / "logits" / "seed_42"
    features_dir = tmp_path / "features" / "seed_42"

    logits_dir.mkdir(parents=True)
    features_dir.mkdir(parents=True)

    np.savez_compressed(
        logits_dir / "calibration.npz",
        **logits_data,
    )

    np.savez_compressed(
        features_dir / "calibration.npz",
        **features_data,
    )

    result = load_aligned_data(
        tmp_path, seed=42, split="calibration"
    )

    assert result["seed"] == 42
    assert result["split"] == "calibration"

    assert result["combined_features"].shape == (3, 4)

    assert torch.allclose(
        result["combined_features"][0],
        torch.tensor([10.0, 11.0, 12.0, 0.1]),
    )


def test_reject_unseen_calibration_corruption(
    tmp_path, example_data
):

    logits_data, features_data = example_data

    logits_data["corruption"] = np.array(
        ["low_contrast"] * 3
    )

    features_data["corruption"] = np.array(
        ["low_contrast"] * 3
    )

    logits_data["severity"] = np.array([1, 1, 1])
    features_data["severity"] = np.array([1, 1, 1])

    logits_dir = tmp_path / "logits" / "seed_42"
    features_dir = tmp_path / "features" / "seed_42"

    logits_dir.mkdir(parents=True)
    features_dir.mkdir(parents=True)

    np.savez_compressed(
        logits_dir / "calibration.npz",
        **logits_data,
    )

    np.savez_compressed(
        features_dir / "calibration.npz",
        **features_data,
    )

    with pytest.raises(
        ValueError, match="Unseen corruption"
    ):
        load_aligned_data(
            tmp_path,
            seed=42,
            split="calibration",
        )
