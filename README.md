# Nuqta-AI

### Arabic Structure-Aware Confidence Calibration for Handwritten Character Recognition

*Beyond recognition, towards trustworthy predictions.*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![Tests](https://img.shields.io/badge/Tests-65%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20In%20Progress-yellow)

## Overview

Nuqta-AI is a research-oriented deep learning project investigating confidence calibration for Arabic handwritten character recognition under image degradation and distribution shift.

Modern neural networks can produce highly confident predictions even when their predictions are incorrect. This problem becomes particularly important when input images are affected by blur, noise, or reduced contrast.

Arabic handwriting introduces an additional structural challenge: several characters share similar body shapes and differ primarily in the number or position of dots.

Nuqta-AI investigates whether incorporating Arabic-specific structural information into sample-dependent temperature scaling can improve prediction reliability beyond conventional confidence calibration methods.

## Research Question

Can Arabic-specific dot stability information improve confidence calibration under image degradation beyond logits-only and general image-quality calibration approaches?

## Research Objectives

- Investigate classifier confidence under image degradation.
- Implement conventional and adaptive temperature scaling.
- Incorporate general image-quality information into confidence calibration.
- Investigate the incremental contribution of Arabic dot stability.
- Evaluate calibration under unseen corruption.
- Preserve the original classifier predictions.
- Establish a reproducible experimental framework.

## Proposed Methodology

Nuqta-AI operates as a post-hoc calibration module applied to a frozen CNN classifier.

The classifier generates raw logits, while a separate feature extraction module analyzes the observed input image.

The proposed calibration network combines classifier logits, general image-quality features, and an Arabic-specific dot stability feature to estimate a positive sample-dependent temperature.

### System Architecture

```mermaid
flowchart TD
    A[AHCD Dataset] --> B[Image Corruption]
    B --> C[Frozen CNN Classifier]
    B --> D[Image Feature Extraction]
    C --> E[28 Raw Logits]
    D --> F[General Quality Features]
    D --> G[Arabic Dot Stability]
    E --> H[Adaptive Calibration MLP]
    F --> H
    G --> H
    H --> I[Positive Temperature]
    E --> J[Temperature Scaling]
    I --> J
    J --> K[Calibrated Probabilities]
    K --> L[Evaluation and Ablation]
```

### Mathematical Formulation

Let z(x) represent the classifier logits for input image x.

The proposed calibration model estimates a sample-dependent temperature:

```text
T(x) = Softplus(MLP([z(x), q(x), s(x)])) + epsilon
```

Where:

- z(x): classifier logits.
- q(x): general image-quality features.
- s(x): Arabic structural dot stability feature.
- epsilon: positive numerical constant.

Calibrated class probabilities are obtained using:

```text
p_calibrated(x) = Softmax(z(x) / T(x))
```

Because the same strictly positive temperature is applied to every class logit for a given sample, temperature scaling preserves the mathematical class ordering.

The calibration network is trained by minimizing Negative Log-Likelihood on held-out calibration data.

## Calibration Methods

| Method | Logits | Quality Features | Dot Stability |
|---|---|---|---|
| Uncalibrated Softmax | Yes | No | No |
| Global Temperature Scaling | Yes | No | No |
| Adaptive Logits | Yes | No | No |
| Adaptive Quality | Yes | Yes | No |
| Nuqta-AI | Yes | Yes | Yes |

## Feature Representation

### General Image-Quality Features

- Blur estimation.
- Noise estimation.
- Contrast estimation.

### Arabic Structural Feature

- Dot stability across multiple foreground thresholds.

The structural feature is intended to estimate the stability of small dot-like connected components without using ground-truth character labels.

### Calibration Network

| Variant | Input Dimension | Hidden Dimension | Output Dimension |
|---|---:|---:|---:|
| Adaptive Logits | 28 | 32 | 1 |
| Adaptive Quality | 31 | 32 | 1 |
| Nuqta-AI | 32 | 32 | 1 |

The network uses ReLU activation and a Softplus-constrained positive temperature output.

## Dataset

The primary dataset is the Arabic Handwritten Characters Dataset (AHCD).

Expected dataset characteristics:

| Property | Value |
|---|---|
| Total samples | 16,800 |
| Official training samples | 13,440 |
| Official test samples | 3,360 |
| Character classes | 28 |
| Image dimensions | 32 × 32 |
| Channels | 1 |

Dataset source, license, citation, and preprocessing details will be documented in `data/README.md` following dataset verification.

### Data Splitting Protocol

The official training set is divided into:

- Training: 80%.
- Validation: 10%.
- Calibration: 10%.

The official test set remains separate.

The classifier is trained using the training split, selected using validation data, and frozen before calibration.

Calibration models are fitted using held-out calibration data.

Test data must never be used for model fitting or hyperparameter selection.

## Image Degradation Protocol

The experimental framework includes:

| Condition | Calibration Fitting | Test Evaluation |
|---|---|---|
| Clean | Yes | Yes |
| Gaussian Blur | Yes | Yes |
| Gaussian Noise | Yes | Yes |
| Low Contrast | No | Yes |

Each corruption is evaluated at three severity levels.

Low contrast is reserved as an unseen corruption during calibration fitting and hyperparameter selection.

## Evaluation Metrics

The following metrics will be used:

- Classification Accuracy.
- Expected Calibration Error (ECE).
- Negative Log-Likelihood (NLL).
- Multiclass Brier Score.

Reliability diagrams, confidence distributions, and corruption severity plots will support experimental analysis.

## Ablation Study

The ablation study investigates the contribution of different information sources:

- Adaptive Logits versus Adaptive Quality.
- Adaptive Quality versus Full Nuqta-AI.

All methods will use the same frozen classifier and evaluation samples within each random seed.

Experiments will be repeated using seeds 42, 123, and 2026.

Results will be reported as mean ± standard deviation.

## Repository Structure

```text
Nuqta-AI/
├── configs/
│   └── default.yaml
├── data/
│   └── README.md
├── docs/
│   └── interfaces.md
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── corruptions.py
│   ├── features.py
│   ├── calibration.py
│   ├── alignment.py
│   ├── pipeline.py
│   ├── metrics.py
│   └── evaluate.py
├── tests/
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_corruptions.py
│   ├── test_features.py
│   ├── test_calibration.py
│   ├── test_alignment.py
│   ├── test_pipeline.py
│   ├── test_integration.py
│   └── test_metrics.py
├── notebooks/
├── experiments/
├── checkpoints/
├── results/
│   ├── figures/
│   └── tables/
├── paper/
├── requirements.txt
├── requirements-lock-cpu.txt
├── .gitignore
└── README.md
```

This structure represents the planned complete project architecture. Some dataset, classifier, feature extraction, and evaluation components are still under development.

## Installation

### Prerequisites

- Python 3.11
- Git
- Conda or a Python virtual environment
- PyTorch
- OpenCV

### Clone the Repository

```bash
git clone https://github.com/Maliii21/Nuqta-AI.git
cd Nuqta-AI
git switch develop
```

Repository access is restricted to authorized collaborators during development.

### Create the Environment

```bash
conda create --prefix ./.venv python=3.11 -y
conda activate ./.venv
```

### Install Dependencies

For CPU-based development:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

For GPU-based classifier training, install the appropriate PyTorch version for the target environment.

The file `requirements-lock-cpu.txt` records the reference CPU development environment.

### Verify Installation

```bash
python -m pip check
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

## Configuration

Project settings are centralized in:

```text
configs/default.yaml
```

The configuration defines:

- Dataset properties and split ratios.
- Random seeds.
- Classifier training settings.
- Calibration hyperparameters.
- Feature definitions.
- Corruption conditions.
- Evaluation metrics.
- Output directories.

### Calibration Hyperparameters

| Parameter | Value |
|---|---:|
| Hidden dimension | 32 |
| Adaptive calibration epochs | 50 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Minimum temperature | 0.0001 |
| Adaptive optimizer | Adam |
| Global temperature optimizer | LBFGS |
| Loss function | Negative Log-Likelihood |
| Random seeds | 42, 123, 2026 |

## Shared Technical Interfaces

The shared technical contract is documented in:

```text
docs/interfaces.md
```

### Tensor Specifications

| Component | Shape |
|---|---|
| Input images | [N, 1, 32, 32] |
| Labels | [N] |
| Classifier logits | [N, 28] |
| General quality features | [N, 3] |
| Dot stability features | [N, 1] |
| Combined features | [N, 4] |
| Adaptive temperatures | [N, 1] |
| Class probabilities | [N, 28] |

The feature order is:

```text
blur, noise, contrast, dot_stability
```

### Data Exchange Format

Classifier logits and extracted features are exchanged using compressed NPZ archives.

Expected paths for seed 42:

```text
data/
├── splits/
│   └── seed_42.csv
├── logits/
│   └── seed_42/
│       ├── calibration.npz
│       └── test.npz
└── features/
    └── seed_42/
        ├── calibration.npz
        └── test.npz
```

The same directory convention applies to seeds 123 and 2026.

Samples are matched using their original sample identifiers, corruption conditions, and severity levels within each experiment seed and split.

## Calibration Module

The calibration module is implemented in:

```text
src/calibration.py
```

It supports:

- Uncalibrated Softmax.
- Global Temperature Scaling.
- Adaptive Logits Calibration.
- Adaptive Quality Calibration.
- Full Nuqta-AI Calibration.
- Calibration-only feature normalization.
- Model fitting using Negative Log-Likelihood.
- Checkpoint saving and loading.

### Basic Usage

The following example demonstrates the calibration API using synthetic inputs:

```python
import torch

from src.calibration import (
    AdaptiveTemperatureScaling,
    fit_adaptive_temperature,
)

torch.manual_seed(42)

logits = torch.randn(32, 28)
labels = torch.randint(0, 28, (32,))
features = torch.rand(32, 4)

model = AdaptiveTemperatureScaling(
    num_classes=28,
    feature_dim=4,
    hidden_dim=32,
)

training_logs = fit_adaptive_temperature(
    model=model,
    logits=logits,
    labels=labels,
    features=features,
    epochs=3,
    seed=42,
)

probabilities = model.predict_proba(
    logits,
    features,
)

print(probabilities.shape)
```

This example demonstrates software functionality only and does not represent an independent evaluation experiment.

## Sample Alignment and Data Validation

Implemented in:

```text
src/alignment.py
```

The alignment module provides:

- Automatic sample matching.
- Feature reordering.
- Duplicate identifier detection.
- Missing sample detection.
- Tensor shape and dtype validation.
- Numerical validity checks.
- Optional label consistency checks.
- Unseen corruption exclusion from calibration archives.

## Automated Calibration Pipeline

Implemented in:

```text
src/pipeline.py
```

The pipeline integrates classifier logits, general image-quality features, and Arabic structural features.

It performs:

1. Loading calibration and test NPZ archives.
2. Sample identifier alignment and validation.
3. Calibration/test sample ID separation checks.
4. Training all four trainable calibration methods.
5. Saving trained calibration checkpoints.
6. Generating test probabilities for all five comparison methods.

### Pipeline Usage

Once the required real-data archives are available:

```python
from src.pipeline import run_calibration_pipeline

result = run_calibration_pipeline(
    config_path="configs/default.yaml",
    seed=42,
    device="auto",
)

predictions = result["predictions"]
labels = result["labels"]
corruptions = result["corruption"]
severities = result["severity"]
``