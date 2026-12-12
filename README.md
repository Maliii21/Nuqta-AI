# Nuqta-AI

### Arabic Structure-Aware Confidence Calibration for Handwritten Character Recognition

*Beyond recognition, towards trustworthy predictions.*

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green)
![Tests](https://img.shields.io/badge/Unit%20Tests-30%20Passed-brightgreen)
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
│   ├── metrics.py
│   └── evaluate.py
├── tests/
│   ├── test_dataset.py
│   ├── test_model.py
│   ├── test_corruptions.py
│   ├── test_features.py
│   ├── test_calibration.py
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

This structure