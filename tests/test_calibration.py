"""Unit tests for Nuqta-AI calibration methods."""

import torch

from src.calibration import (
    TemperatureScaling,
    uncalibrated_softmax,
)


def test_softmax_probabilities():
    logits = torch.randn(8, 28)
    probabilities = uncalibrated_softmax(logits)

    assert probabilities.shape == (8, 28)
    assert torch.all(probabilities >= 0)
    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(8),
        atol=1e-6,
    )


def test_temperature_is_positive():
    model = TemperatureScaling()

    assert model.temperature.item() > 0


def test_initial_temperature():
    model = TemperatureScaling()

    assert torch.allclose(
        model.temperature,
        torch.tensor(1.0),
        atol=1e-6,
    )


def test_predictions_are_preserved():
    logits = torch.randn(16, 28)
    model = TemperatureScaling()

    for value in [-5.0, 0.0, 5.0]:
        with torch.no_grad():
            model.raw_temperature.fill_(value)

        calibrated_logits = model(logits)

        assert torch.equal(
            logits.argmax(dim=1),
            calibrated_logits.argmax(dim=1),
        )


def test_calibrated_probabilities():
    logits = torch.randn(8, 28)
    model = TemperatureScaling()

    probabilities = model.predict_proba(logits)

    assert probabilities.shape == (8, 28)
    assert torch.all(probabilities >= 0)
    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(8),
        atol=1e-6,
    )


def test_temperature_receives_gradient():
    model = TemperatureScaling()
    logits = torch.randn(8, 28)
    labels = torch.arange(8)

    loss = torch.nn.functional.cross_entropy(
        model(logits), labels
    )
    loss.backward()

    assert model.raw_temperature.grad is not None
    assert torch.isfinite(model.raw_temperature.grad)

def test_temperature_training_reduces_nll():
    from src.calibration import fit_temperature

    logits = torch.tensor([
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ])

    labels = torch.tensor([0, 0, 1, 2])

    model = TemperatureScaling()

    results = fit_temperature(
        model, logits, labels
    )

    assert results["nll_after"] < results["nll_before"]
    assert results["temperature"] > 1.0


def test_training_preserves_predictions():
    from src.calibration import fit_temperature

    logits = torch.tensor([
        [8.0, 2.0, 1.0],
        [1.0, 9.0, 2.0],
        [1.0, 2.0, 8.0],
        [9.0, 1.0, 2.0],
    ])

    labels = torch.tensor([0, 2, 2, 1])

    original_predictions = logits.argmax(dim=1)

    model = TemperatureScaling()

    fit_temperature(model, logits, labels)

    calibrated_predictions = model(logits).argmax(dim=1)

    assert torch.equal(
        original_predictions,
        calibrated_predictions,
    )


def test_training_does_not_modify_logits():
    from src.calibration import fit_temperature

    logits = torch.tensor([
        [5.0, 1.0, 0.0],
        [1.0, 5.0, 0.0],
        [0.0, 1.0, 5.0],
    ], requires_grad=True)

    labels = torch.tensor([0, 0, 2])

    original_logits = logits.detach().clone()

    model = TemperatureScaling()

    fit_temperature(model, logits, labels)

    assert torch.equal(
        logits.detach(),
        original_logits,
    )

    assert logits.grad is None

from src.calibration import AdaptiveTemperatureScaling


def test_adaptive_logits_shape():
    model = AdaptiveTemperatureScaling(
        feature_dim=0
    )

    logits = torch.randn(16, 28)

    temperatures = model.predict_temperature(logits)

    assert temperatures.shape == (16, 1)
    assert model(logits).shape == (16, 28)


def test_adaptive_quality_shape():
    model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 3)

    temperatures = model.predict_temperature(
        logits, features
    )

    assert temperatures.shape == (16, 1)


def test_nuqta_ai_shape():
    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)

    probabilities = model.predict_proba(
        logits, features
    )

    assert probabilities.shape == (16, 28)


def test_adaptive_temperature_positive():
    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)

    temperatures = model.predict_temperature(
        logits, features
    )

    assert torch.all(temperatures > 0)


def test_adaptive_initial_temperature():
    model = AdaptiveTemperatureScaling()

    logits = torch.randn(16, 28)

    temperatures = model.predict_temperature(logits)

    assert torch.allclose(
        temperatures,
        torch.ones_like(temperatures),
        atol=1e-6,
    )


def test_adaptive_preserves_predictions():
    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    # Use nonzero weights to test nontrivial scaling.
    with torch.no_grad():
        model.network[-1].weight.fill_(0.2)

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)

    calibrated_logits = model(logits, features)

    assert torch.equal(
        logits.argmax(dim=1),
        calibrated_logits.argmax(dim=1),
    )


def test_adaptive_probabilities():
    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)

    probabilities = model.predict_proba(
        logits, features
    )

    assert torch.all(probabilities >= 0)

    assert torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(16),
        atol=1e-6,
    )


def test_adaptive_gradient_flow():
    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)
    labels = torch.arange(16)

    loss = torch.nn.functional.cross_entropy(
        model(logits, features),
        labels,
    )

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_adaptive_rejects_invalid_features():
    import pytest

    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)

    with pytest.raises(ValueError):
        model(logits)

    with pytest.raises(ValueError):
        model(logits, torch.randn(16, 3))

from src.calibration import fit_adaptive_temperature


def test_feature_normalization():

    model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    features = torch.tensor([
        [100.0, 10.0, 0.2],
        [200.0, 20.0, 0.4],
        [300.0, 30.0, 0.6],
    ])

    model.fit_feature_normalizer(features)

    normalized = (
        features - model.feature_mean
    ) / model.feature_std

    assert torch.allclose(
        normalized.mean(dim=0),
        torch.zeros(3),
        atol=1e-6,
    )

    assert torch.allclose(
        normalized.std(dim=0, unbiased=False),
        torch.ones(3),
        atol=1e-6,
    )


def test_constant_feature_normalization():

    model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    features = torch.ones(10, 3)

    model.fit_feature_normalizer(features)

    normalized = (
        features - model.feature_mean
    ) / model.feature_std

    assert torch.isfinite(normalized).all()

    assert torch.allclose(
        normalized,
        torch.zeros_like(normalized),
    )


def test_adaptive_training_reduces_nll():

    torch.manual_seed(42)

    logits = torch.tensor([
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
    ]).repeat(16, 1)

    labels = torch.tensor(
        [0, 0, 1, 2]
    ).repeat(16)

    model = AdaptiveTemperatureScaling(
        num_classes=3
    )

    results = fit_adaptive_temperature(
        model,
        logits,
        labels,
        epochs=30,
        learning_rate=0.01,
    )

    assert (
        results["nll_after"]
        < results["nll_before"]
    )

    assert len(results["history"]) == 30


def test_adaptive_training_preserves_predictions():

    torch.manual_seed(42)

    logits = torch.randn(32, 28)
    features = torch.randn(32, 4)
    labels = torch.randint(0, 28, (32,))

    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    fit_adaptive_temperature(
        model,
        logits,
        labels,
        features,
        epochs=5,
    )

    assert torch.equal(
        logits.argmax(dim=1),
        model(logits, features).argmax(dim=1),
    )


def test_adaptive_training_detaches_inputs():

    torch.manual_seed(42)

    logits = torch.randn(
        16, 28, requires_grad=True
    )

    features = torch.randn(
        16, 4, requires_grad=True
    )

    labels = torch.randint(0, 28, (16,))

    original_logits = logits.detach().clone()
    original_features = features.detach().clone()

    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    fit_adaptive_temperature(
        model,
        logits,
        labels,
        features,
        epochs=3,
    )

    assert logits.grad is None
    assert features.grad is None

    assert torch.equal(
        logits.detach(),
        original_logits,
    )

    assert torch.equal(
        features.detach(),
        original_features,
    )


def test_normalization_saved_in_state_dict():

    model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    features = torch.tensor([
        [10.0, 20.0, 30.0],
        [20.0, 40.0, 60.0],
    ])

    model.fit_feature_normalizer(features)

    restored_model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    restored_model.load_state_dict(
        model.state_dict()
    )

    assert torch.equal(
        model.feature_mean,
        restored_model.feature_mean,
    )

    assert torch.equal(
        model.feature_std,
        restored_model.feature_std,
    )

    logits = torch.randn(2, 28)

    assert torch.allclose(
        model(logits, features),
        restored_model(logits, features),
    )
from src.calibration import (
    save_calibration_model,
    load_calibration_model,
)


def test_global_model_save_load(tmp_path):

    model = TemperatureScaling()

    with torch.no_grad():
        model.raw_temperature.fill_(2.0)

    logits = torch.randn(8, 28)

    path = tmp_path / "global_model.pt"

    save_calibration_model(model, path)

    restored = load_calibration_model(path)

    assert isinstance(
        restored, TemperatureScaling
    )

    assert torch.allclose(
        model.temperature,
        restored.temperature,
    )

    assert torch.allclose(
        model.predict_proba(logits),
        restored.predict_proba(logits),
    )

    assert not restored.training


def test_adaptive_logits_save_load(tmp_path):

    model = AdaptiveTemperatureScaling(
        feature_dim=0,
        hidden_dim=16,
    )

    with torch.no_grad():
        model.network[-1].weight.fill_(0.2)

    logits = torch.randn(8, 28)

    path = tmp_path / "adaptive_logits.pt"

    save_calibration_model(model, path)

    restored = load_calibration_model(path)

    assert restored.feature_dim == 0
    assert restored.hidden_dim == 16

    assert torch.allclose(
        model.predict_proba(logits),
        restored.predict_proba(logits),
    )


def test_adaptive_quality_save_load(tmp_path):

    model = AdaptiveTemperatureScaling(
        feature_dim=3
    )

    logits = torch.randn(8, 28)
    features = torch.randn(8, 3) * 10

    model.fit_feature_normalizer(features)

    with torch.no_grad():
        model.network[-1].weight.fill_(0.2)

    path = tmp_path / "adaptive_quality.pt"

    save_calibration_model(model, path)

    restored = load_calibration_model(path)

    assert restored.feature_dim == 3

    assert torch.allclose(
        model.predict_proba(logits, features),
        restored.predict_proba(logits, features),
    )


def test_nuqta_ai_save_load(tmp_path):

    model = AdaptiveTemperatureScaling(
        feature_dim=4
    )

    logits = torch.randn(16, 28)
    features = torch.randn(16, 4)
    labels = torch.randint(0, 28, (16,))

    fit_adaptive_temperature(
        model,
        logits,
        labels,
        features,
        epochs=3,
    )

    path = tmp_path / "nuqta_ai.pt"

    save_calibration_model(model, path)

    restored = load_calibration_model(path)

    assert restored.feature_dim == 4

    assert torch.equal(
        model.feature_mean,
        restored.feature_mean,
    )

    assert torch.equal(
        model.feature_std,
        restored.feature_std,
    )

    assert torch.allclose(
        model.predict_temperature(
            logits, features
        ),
        restored.predict_temperature(
            logits, features
        ),
    )

    assert torch.allclose(
        model.predict_proba(logits, features),
        restored.predict_proba(logits, features),
    )

    assert not restored.training


def test_checkpoint_creates_directory(tmp_path):

    model = TemperatureScaling()

    path = (
        tmp_path
        / "checkpoints"
        / "seed_42"
        / "temperature_scaling.pt"
    )

    save_calibration_model(model, path)

    assert path.exists()
    assert path.is_file()


def test_invalid_checkpoint_version(tmp_path):

    import pytest

    path = tmp_path / "invalid.pt"

    torch.save(
        {"format_version": 999},
        path,
    )

    with pytest.raises(ValueError):
        load_calibration_model(path)
