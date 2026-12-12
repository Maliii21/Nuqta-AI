# Nuqta-AI

### Arabic Structure-Aware Confidence Calibration for Handwritten Character Recognition

**Beyond recognition, towards trustworthy predictions.**

## Overview

Nuqta-AI is a deep learning research project that aims to improve the reliability of Arabic handwritten character recognition models through structure-aware confidence calibration.

The proposed approach combines image quality features, Arabic-specific dot stability features, and classifier outputs to adjust prediction confidence without retraining the original classifier.

## Objectives

- Reduce overconfident incorrect predictions.
- Improve confidence calibration under image degradation.
- Investigate the contribution of Arabic-specific structural features.
- Preserve the original classifier's predictions and accuracy.
- Identify unreliable predictions that may require human review.

## Methodology

1. Train a lightweight CNN on the AHCD dataset.
2. Freeze the trained classifier.
3. Extract image quality and dot stability features.
4. Develop a lightweight adaptive calibration module.
5. Compare the proposed method with existing calibration baselines.
6. Evaluate performance under clean and corrupted image conditions.

## Datasets

- AHCD — Primary dataset.
- Hijja — Optional cross-dataset evaluation.

## Evaluation Metrics

- Expected Calibration Error (ECE)
- Negative Log-Likelihood (NLL)
- Brier Score
- Classification Accuracy
- Risk-Coverage Analysis (optional)

## Technologies

Python, PyTorch, OpenCV, NumPy, Scikit-learn, Matplotlib, Google Colab.

## Team Members

| Member | Responsibility |
|---|---|
| Maryam | Calibration & System Integration |
| Menna Osama | Dataset Preparation & CNN Model |
| Catherine | Image Quality & Structural Features |
| Habiba | Evaluation & Experiments |

## Project Status

Under development.

The proposed method and its expected improvements are subject to experimental validation.
