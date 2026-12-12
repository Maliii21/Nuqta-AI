"""Confidence calibration methods for Nuqta-AI."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def uncalibrated_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Convert raw classifier logits into probabilities."""
    return F.softmax(logits, dim=-1)


class TemperatureScaling(nn.Module):
    """Global temperature scaling with a positive temperature."""

    def __init__(self, min_temperature: float = 1e-4):
        super().__init__()

        if not 0 < min_temperature < 1:
            raise ValueError("min_temperature must be between 0 and 1")

        self.min_temperature = min_temperature

        initial_value = math.log(
            math.expm1(1.0 - min_temperature)
        )

        self.raw_temperature = nn.Parameter(
            torch.tensor(initial_value, dtype=torch.float32)
        )

    @property
    def temperature(self) -> torch.Tensor:
        """Return a strictly positive temperature."""
        return (
            F.softplus(self.raw_temperature)
            + self.min_temperature
        )

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Return temperature-scaled logits."""
        return logits / self.temperature

    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated class probabilities."""
        return F.softmax(self.forward(logits), dim=-1)

def fit_temperature(
    model: TemperatureScaling,
    logits: torch.Tensor,
    labels: torch.Tensor,
    learning_rate: float = 0.01,
    max_iter: int = 100,
) -> dict:
    """Fit global temperature using calibration-set NLL."""

    logits = logits.detach()
    labels = labels.detach().long()

    model = model.to(logits.device)
    labels = labels.to(logits.device)

    model.train()

    with torch.no_grad():
        nll_before = F.cross_entropy(
            model(logits), labels
        ).item()

    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=learning_rate,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()

        scaled_logits = model(logits)

        loss = F.cross_entropy(
            scaled_logits, labels
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    model.eval()

    with torch.no_grad():
        nll_after = F.cross_entropy(
            model(logits), labels
        ).item()

    return {
        "temperature": model.temperature.item(),
        "nll_before": nll_before,
        "nll_after": nll_after,
    }
