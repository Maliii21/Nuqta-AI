"""Confidence calibration methods for Nuqta-AI."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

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
        self.hidden_dim = hidden_dim
        self.min_temperature = min_temperature
        self.register_buffer(
            "feature_mean",
            torch.zeros(feature_dim),
        )

        self.register_buffer(
            "feature_std",
            torch.ones(feature_dim),
        )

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

    @torch.no_grad()
    def fit_feature_normalizer(
        self,
        features: torch.Tensor,
    ) -> None:
        """Fit normalization using calibration features only."""

        if self.feature_dim == 0:
            raise ValueError(
                "Logits-only model has no extra features"
            )

        if (
            features.ndim != 2
            or features.shape[1] != self.feature_dim
            or features.shape[0] == 0
        ):
            raise ValueError("Invalid features shape")

        features = features.detach().to(
            device=self.feature_mean.device,
            dtype=self.feature_mean.dtype,
        )

        if not torch.isfinite(features).all():
            raise ValueError("Features must be finite")

        mean = features.mean(dim=0)

        std = features.std(
            dim=0,
            unbiased=False,
        )

        std = torch.where(
            std > 1e-6,
            std,
            torch.ones_like(std),
        )

        self.feature_mean.copy_(mean)
        self.feature_std.copy_(std)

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

            normalized_features = (
                features - self.feature_mean
            ) / self.feature_std

            inputs = torch.cat(
                [logits, normalized_features],
                dim=1,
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

def fit_adaptive_temperature(
    model: AdaptiveTemperatureScaling,
    logits: torch.Tensor,
    labels: torch.Tensor,
    features: torch.Tensor | None = None,
    epochs: int = 50,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    seed: int = 42,
) -> dict:
    """Train adaptive calibration using calibration-set NLL."""

    if epochs < 1 or batch_size < 1:
        raise ValueError("Invalid training settings")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    logits = logits.detach()

    if (
        logits.ndim != 2
        or logits.shape[0] == 0
        or logits.shape[1] != model.num_classes
    ):
        raise ValueError("Invalid logits shape")

    if not torch.isfinite(logits).all():
        raise ValueError("Logits must be finite")

    labels = labels.detach().to(
        device=logits.device,
        dtype=torch.long,
    )

    if labels.shape != (logits.shape[0],):
        raise ValueError("Invalid labels shape")

    if torch.any(labels < 0) or torch.any(
        labels >= model.num_classes
    ):
        raise ValueError("Invalid class labels")

    model = model.to(
        device=logits.device,
        dtype=logits.dtype,
    )

    if model.feature_dim > 0:

        if features is None:
            raise ValueError("Features are required")

        features = features.detach().to(
            device=logits.device,
            dtype=logits.dtype,
        )

        if features.shape != (
            logits.shape[0],
            model.feature_dim,
        ):
            raise ValueError("Invalid features shape")

        model.fit_feature_normalizer(features)

    elif features is not None:
        raise ValueError("Expected logits only")

    model.eval()

    with torch.no_grad():
        nll_before = F.cross_entropy(
            model(logits, features),
            labels,
        ).item()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    history = []

    num_samples = logits.shape[0]

    for epoch in range(epochs):

        model.train()

        indices = torch.randperm(
            num_samples,
            generator=generator,
        ).to(logits.device)

        total_loss = 0.0

        for start in range(
            0, num_samples, batch_size
        ):

            batch_indices = indices[
                start:start + batch_size
            ]

            batch_logits = logits[batch_indices]
            batch_labels = labels[batch_indices]

            batch_features = (
                features[batch_indices]
                if features is not None
                else None
            )

            optimizer.zero_grad()

            scaled_logits = model(
                batch_logits,
                batch_features,
            )

            loss = F.cross_entropy(
                scaled_logits,
                batch_labels,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite calibration loss"
                )

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * len(batch_indices)
            )

        epoch_loss = total_loss / num_samples

        history.append(epoch_loss)

    model.eval()

    with torch.no_grad():

        nll_after = F.cross_entropy(
            model(logits, features),
            labels,
        ).item()

        temperatures = model.predict_temperature(
            logits, features
        )

    return {
        "nll_before": nll_before,
        "nll_after": nll_after,
        "temperature_mean": temperatures.mean().item(),
        "temperature_min": temperatures.min().item(),
        "temperature_max": temperatures.max().item(),
        "history": history,
    }

def save_calibration_model(
    model: nn.Module,
    path: str | Path,
) -> None:
    """Save calibration architecture and learned parameters."""

    path = Path(path)

    if isinstance(model, TemperatureScaling):

        model_type = "temperature_scaling"

        config = {
            "min_temperature": model.min_temperature,
        }

    elif isinstance(model, AdaptiveTemperatureScaling):

        model_type = "adaptive_temperature_scaling"

        config = {
            "num_classes": model.num_classes,
            "feature_dim": model.feature_dim,
            "hidden_dim": model.hidden_dim,
            "min_temperature": model.min_temperature,
        }

    else:
        raise TypeError(
            "Unsupported calibration model"
        )

    checkpoint = {
        "format_version": 1,
        "model_type": model_type,
        "config": config,
        "state_dict": model.state_dict(),
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(checkpoint, path)

def load_calibration_model(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Restore a saved calibration model."""

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    if checkpoint.get("format_version") != 1:
        raise ValueError(
            "Unsupported checkpoint format"
        )

    model_type = checkpoint["model_type"]
    config = checkpoint["config"]

    if model_type == "temperature_scaling":

        model = TemperatureScaling(**config)

    elif model_type == "adaptive_temperature_scaling":

        model = AdaptiveTemperatureScaling(**config)

    else:
        raise ValueError(
            f"Unknown model type: {model_type}"
        )

    state_dict = checkpoint["state_dict"]

    parameter_dtype = next(
        tensor.dtype
        for tensor in state_dict.values()
        if tensor.is_floating_point()
    )

    model = model.to(
        device=device,
        dtype=parameter_dtype,
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model
