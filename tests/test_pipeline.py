import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.pipeline import (
    METHODS,
    set_random_seed,
    get_method_features,
    verify_split_separation,
    fit_all_methods,
    save_all_models,
    load_all_models,
    predict_all_methods,
)


@pytest.fixture
def config():

    return {
        "calibration": {
            "hidden_dim": 32,
            "min_temperature": 0.0001,
            "epochs": 3,
            "batch_size": 16,
            "learning_rate": 0.001,
        }
    }


@pytest.fixture
def calibration_data():

    torch.manual_seed(42)

    quality = torch.randn(32, 3)
    dots = torch.rand(32, 1)

    return {
        "seed": 42,
        "split": "calibration",
        "sample_ids": np.array([
            f"CAL_{i}" for i in range(32)
        ]),
        "corruption": np.array(["clean"] * 32),
        "severity": np.zeros(32, dtype=np.int64),
        "logits": torch.randn(32, 28),
        "labels": torch.randint(0, 28, (32,)),
        "quality_features": quality,
        "dot_features": dots,
        "combined_features": torch.cat(
            [quality, dots], dim=1
        ),
    }


@pytest.fixture
def test_data(calibration_data):

    data = calibration_data.copy()

    data["split"] = "test"

    data["sample_ids"] = np.array([
        f"TEST_{i}" for i in range(32)
    ])

    data["logits"] = torch.randn(32, 28)

    data["labels"] = torch.randint(
        0, 28, (32,)
    )

    data["quality_features"] = torch.randn(32, 3)
    data["dot_features"] = torch.rand(32, 1)

    data["combined_features"] = torch.cat(
        [
            data["quality_features"],
            data["dot_features"],
        ],
        dim=1,
    )

    return data


@pytest.fixture
def trained_models(calibration_data, config):

    models, logs = fit_all_methods(
        calibration_data,
        config,
        seed=42,
        device="cpu",
    )

    return models, logs


def test_seed_reproducibility():

    set_random_seed(42)
    first = torch.randn(10)

    set_random_seed(42)
    second = torch.randn(10)

    assert torch.equal(first, second)


def test_method_feature_selection(calibration_data):

    assert get_method_features(
        "adaptive_logits",
        calibration_data,
    ) is None

    assert get_method_features(
        "adaptive_quality",
        calibration_data,
    ).shape == (32, 3)

    assert get_method_features(
        "nuqta_ai",
        calibration_data,
    ).shape == (32, 4)


def test_invalid_method(calibration_data):

    with pytest.raises(ValueError):
        get_method_features(
            "unknown_method",
            calibration_data,
        )


def test_disjoint_splits(
    calibration_data, test_data
):

    verify_split_separation(
        calibration_data,
        test_data,
    )


def test_detect_data_leakage(
    calibration_data, test_data
):

    test_data["sample_ids"] = (
        calibration_data["sample_ids"].copy()
    )

    with pytest.raises(
        ValueError, match="Data leakage"
    ):
        verify_split_separation(
            calibration_data,
            test_data,
        )


def test_reject_test_training(test_data, config):

    with pytest.raises(
        ValueError, match="calibration data"
    ):
        fit_all_methods(
            test_data,
            config,
            seed=42,
            device="cpu",
        )


def test_reject_unseen_corruption(
    calibration_data, config
):

    calibration_data["corruption"] = np.array(
        ["low_contrast"] * 32
    )

    with pytest.raises(
        ValueError, match="Unseen corruption"
    ):
        fit_all_methods(
            calibration_data,
            config,
            seed=42,
            device="cpu",
        )


def test_all_models_are_trained(trained_models):

    models, logs = trained_models

    assert set(models) == set(METHODS[1:])
    assert set(logs) == set(METHODS[1:])

    for method in METHODS[1:]:

        assert np.isfinite(
            logs[method]["nll_before"]
        )

        assert np.isfinite(
            logs[method]["nll_after"]
        )


def test_all_prediction_shapes(
    trained_models, test_data
):

    models, _ = trained_models

    predictions = predict_all_methods(
        models,
        test_data,
    )

    assert set(predictions) == set(METHODS)

    for probabilities in predictions.values():

        assert probabilities.shape == (32, 28)

        assert torch.isfinite(probabilities).all()

        assert torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(32),
            atol=1e-6,
        )


def test_predictions_preserve_classes(
    trained_models, test_data
):

    models, _ = trained_models

    predictions = predict_all_methods(
        models,
        test_data,
    )

    original_classes = (
        test_data["logits"].argmax(dim=1)
    )

    for probabilities in predictions.values():

        assert torch.equal(
            probabilities.argmax(dim=1),
            original_classes,
        )


def test_save_and_load_all_models(
    trained_models, test_data, tmp_path
):

    models, _ = trained_models

    save_all_models(
        models,
        tmp_path,
        seed=42,
    )

    for method in METHODS[1:]:

        path = (
            tmp_path
            / "seed_42"
            / f"{method}.pt"
        )

        assert path.exists()

    restored = load_all_models(
        tmp_path,
        seed=42,
        device="cpu",
    )

    original_predictions = predict_all_methods(
        models,
        test_data,
    )

    restored_predictions = predict_all_methods(
        restored,
        test_data,
    )

    for method in METHODS:

        assert torch.allclose(
            original_predictions[method],
            restored_predictions[method],
        )


def test_inference_does_not_update_models(
    trained_models, test_data
):

    models, _ = trained_models

    before = {
        method: {
            key: value.clone()
            for key, value in model.state_dict().items()
        }
        for method, model in models.items()
    }

    predict_all_methods(models, test_data)

    for method, model in models.items():

        for key, value in model.state_dict().items():

            assert torch.equal(
                value,
                before[method][key],
            )


def test_inference_does_not_use_labels(
    trained_models, test_data
):

    models, _ = trained_models

    first = predict_all_methods(
        models,
        test_data,
    )

    modified_data = test_data.copy()

    modified_data["labels"] = (
        test_data["labels"] + 1
    ) % 28

    second = predict_all_methods(
        models,
        modified_data,
    )

    for method in METHODS:

        assert torch.equal(
            first[method],
            second[method],
        )


def test_scaled_logits_output(
    trained_models, test_data
):
    models, _ = trained_models

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    assert set(predictions) == set(METHODS)
    assert set(scaled_logits) == set(METHODS)

    for method in METHODS:
        assert scaled_logits[method].shape == (32, 28)
        assert predictions[method].shape == (32, 28)

    # Verify that each method returns its actual model output.
    with torch.no_grad():

        for method in METHODS[1:]:

            model = models[method]

            features = get_method_features(
                method,
                test_data,
            )

            if method == "temperature_scaling":
                expected = model(test_data["logits"])
            else:
                expected = model(
                    test_data["logits"],
                    features,
                )

            torch.testing.assert_close(
                scaled_logits[method],
                expected.cpu(),
            )


def test_uncalibrated_logits_unchanged(
    trained_models, test_data
):
    models, _ = trained_models

    original_logits = test_data["logits"].clone()

    _, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    assert torch.equal(
        scaled_logits["uncalibrated"],
        original_logits,
    )

    assert torch.equal(
        test_data["logits"],
        original_logits,
    )


def test_scaled_logits_probability_consistency(
    trained_models, test_data
):
    models, _ = trained_models

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    for method in METHODS:

        expected = F.softmax(
            scaled_logits[method],
            dim=-1,
        )

        torch.testing.assert_close(
            predictions[method],
            expected,
            atol=1e-6,
            rtol=1e-6,
        )


def test_scaled_logits_preserve_classes(
    trained_models, test_data
):
    models, _ = trained_models

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    original_classes = (
        test_data["logits"].argmax(dim=1)
    )

    for method in METHODS:

        assert torch.equal(
            scaled_logits[method].argmax(dim=1),
            original_classes,
        )

        assert torch.equal(
            predictions[method].argmax(dim=1),
            original_classes,
        )


def test_scaled_logits_cpu_and_finite(
    trained_models, test_data
):
    models, _ = trained_models

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    for method in METHODS:

        for tensor in (
            predictions[method],
            scaled_logits[method],
        ):

            assert tensor.device.type == "cpu"
            assert tensor.dtype == torch.float32
            assert torch.isfinite(tensor).all()
            assert not tensor.requires_grad


def test_prediction_api_backward_compatibility(
    trained_models, test_data
):
    models, _ = trained_models

    original_output = predict_all_methods(
        models,
        test_data,
    )

    predictions, scaled_logits = predict_all_methods(
        models,
        test_data,
        return_logits=True,
    )

    assert isinstance(original_output, dict)
    assert set(original_output) == set(METHODS)
    assert set(scaled_logits) == set(METHODS)

    for method in METHODS:

        assert torch.equal(
            original_output[method],
            predictions[method],
        )


def test_stable_nll_extreme_logits(
    trained_models, test_data
):
    models, _ = trained_models

    extreme_data = test_data.copy()

    logits = torch.zeros(
        (32, 28),
        dtype=torch.float32,
    )

    logits[:, 0] = 1000.0
    logits[:, 1] = -1000.0

    labels = torch.ones(
        32,
        dtype=torch.long,
    )

    extreme_data["logits"] = logits
    extreme_data["labels"] = labels

    predictions, scaled_logits = predict_all_methods(
        models,
        extreme_data,
        return_logits=True,
    )

    for method in METHODS:

        nll = F.cross_entropy(
            scaled_logits[method],
            labels,
        )

        assert torch.isfinite(nll)
        assert nll.item() >= 0.0

    stable_nll = F.cross_entropy(
        scaled_logits["uncalibrated"],
        labels,
    )

    true_class_probabilities = (
        predictions["uncalibrated"]
        .gather(1, labels.unsqueeze(1))
        .squeeze(1)
    )

    clipped_nll = -torch.log(
        true_class_probabilities.double().clamp_min(
            1e-12
        )
    ).mean()

    assert stable_nll.item() == pytest.approx(2000.0)

    assert clipped_nll.item() == pytest.approx(
        27.631021,
        abs=1e-5,
    )

    assert stable_nll.item() > clipped_nll.item()
