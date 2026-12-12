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
