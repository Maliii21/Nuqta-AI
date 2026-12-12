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

class AdaptiveTemperatureScaling(nn.Module):
    """Sample-dependent temperature scaling."""

    def __init__(
        self,
        num_classes: int = 28,
        feature_dim: int = 0,
        hidden_dim: int = 32,
        min_temperature: float = 1e-4,
    ):
        super().__init__()

        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")

        if feature_dim < 0 or hidden_dim < 1:
            raise ValueError("Invalid network dimensions")

        if not 0 < min_temperature < 1:
            raise ValueError(
                "min_temperature must be between 0 and 1"
            )

        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.min_temperature = min_temperature

        input_dim = num_classes + feature_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Start with temperature approximately equal to 1.
        initial_value = math.log(
            math.expm1(1.0 - min_temperature)
        )

        nn.init.zeros_(self.network[-1].weight)
        nn.init.constant_(
            self.network[-1].bias, initial_value
        )

    def predict_temperature(
        self,
        logits: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:

        if (
            logits.ndim != 2
            or logits.shape[1] != self.num_classes
        ):
            raise ValueError("Invalid logits shape")

        if self.feature_dim == 0:
            if features is not None:
                raise ValueError(
                    "This model expects logits only"
                )

            inputs = logits

        else:
            if features is None:
                raise ValueError(
                    "Additional features are required"
                )

            expected_shape = (
                logits.shape[0],
                self.feature_dim,
            )

            if features.shape != expected_shape:
                raise ValueError(
                    f"Expected features shape {expected_shape}"
                )

            features = features.to(
                device=logits.device,
                dtype=logits.dtype,
            )

            inputs = torch.cat(
                [logits, features], dim=1
            )

        raw_temperature = self.network(inputs)

        temperature = (
            F.softplus(raw_temperature)
            + self.min_temperature
        )

        return temperature

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:

        temperature = self.predict_temperature(
            logits, features
        )

        return logits / temperature

    def predict_proba(
        self,
        logits: torch.Tensor,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:

        return F.softmax(
            self.forward(logits, features),
            dim=-1,
        )
