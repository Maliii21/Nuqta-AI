# Nuqta-AI — Shared Technical Contract

**Version:** 1.1
**Project:** Arabic Structure-Aware Confidence Calibration for Handwritten Character Recognition

## 1. Objective

This document defines the shared technical interfaces between dataset preparation, classifier training, image corruption, feature extraction, confidence calibration, and experimental evaluation.

All team members must follow these interfaces to ensure reproducibility and successful system integration.

## 2. Team Responsibilities

| Member | Responsibility | Issues |
|---|---|---|
| Maryam | Calibration, setup, integration | #1, #2 |
| Menna Osama | Dataset and CNN classifier | #3, #4 |
| Catherine | Corruptions and feature extraction | #5, #6 |
| Habiba | Evaluation and experiments | #7, #8 |
| All members | Research paper and presentation | #9 |

## 3. Dataset Specification

- Dataset: AHCD.
- Number of classes: 28.
- Image dimensions: 32 × 32.
- Channels: 1 (grayscale).
- Image dtype: float32.
- Pixel range: [0, 1].
- Label dtype: int64.
- Label range: 0–27.
- Use a consistent class mapping throughout the project.
- Preserve the original dataset sample identifiers.
- Document image orientation and foreground/background polarity.

### Dataset Splits

Split the official training set into:

- Training: 80%.
- Validation: 10%.
- Calibration: 10%.

Keep the official test set completely separate.

Use stratified splitting where possible. Save split assignments and verify that no original sample appears in multiple splits.

The calibration split must not be used to train the CNN.

Any calibration hyperparameter selection must use separate development data, never the official test set.

## 4. Shared Tensor Interfaces

| Variable | Shape | Data Type |
|---|---|---|
| images | [N, 1, 32, 32] | float32 |
| labels | [N] | int64 |
| logits | [N, 28] | float32 |
| scaled_logits | [N, 28] | float32 |
| quality_features | [N, 3] | float32 |
| dot_features | [N, 1] | float32 |
| combined_features | [N, 4] | float32 |
| temperatures | [N, 1] | float32 |
| probabilities | [N, 28] | float32 |
| sample_ids | [N] | string |

All numerical inputs must contain finite values.

The classifier must export raw logits, not Softmax probabilities.
The calibration pipeline returns method-specific scaled logits
and their corresponding Softmax probabilities.

For the uncalibrated baseline, scaled_logits contains the
original raw classifier logits without temperature scaling.

Scaled logits and probabilities must preserve the original
predicted class and sample ordering.

## 5. Feature Ordering

General-quality features must use the following exact column order:

1. blur
2. noise
3. contrast

The full Nuqta-AI feature vector must use:

1. blur
2. noise
3. contrast
4. dot_stability

Feature extraction must use the same corrupted image presented to the classifier, before any classifier-specific standardization.

Export raw feature values. The calibration module performs feature standardization internally.

Normalization statistics must be fitted using calibration-training features only and reused unchanged during evaluation.

Document feature formulas, value ranges, and handling of edge cases.

## 6. Corruption Protocol

Supported corruption names:

- clean
- gaussian_blur
- gaussian_noise
- low_contrast

Severity levels:

- 0: clean
- 1: mild
- 2: moderate
- 3: severe

Calibration conditions:

- clean
- gaussian_blur
- gaussian_noise

Test conditions:

- clean
- gaussian_blur
- gaussian_noise
- low_contrast

Low contrast must remain unseen during calibration fitting and hyperparameter selection.

Corruptions must be deterministic for a given sample, corruption type, severity, and seed.

Exact corruption parameters must be documented and agreed upon before running final experiments.

## 7. Sample Alignment

Every exported sample must include:

- sample_id
- split
- seed
- corruption
- severity

The combined fields form a unique sample-condition identifier.

Logits and features must be matched using these identifiers, not row position alone.

Before calibration:

- Verify that identifiers are unique.
- Verify that logits and features contain matching identifiers.
- Verify matching labels where available.
- Reject missing or duplicated samples.
- Reorder arrays into identical sample order.

## 8. Export Format

Use NumPy compressed archives (.npz) for numerical data exchange.

Suggested directory structure:

    data/
      splits/
        seed_42.csv
        seed_123.csv
        seed_2026.csv
      logits/
        seed_42/
          calibration.npz
          test.npz
      features/
        seed_42/
          calibration.npz
          test.npz

Logits archives must contain:

- sample_ids
- logits
- labels
- corruption
- severity

Feature archives must contain:

- sample_ids
- quality_features
- dot_features
- corruption
- severity

The split and seed must be identifiable from the file path and documented metadata.

Store identifiers as NumPy Unicode arrays, not Python object arrays.

Load archives using allow_pickle=False.

Repeat the same directory structure for all three seeds.

## 9. Calibration Methods

The following method identifiers must be used consistently:

| Method ID | Input |
|---|---|
| uncalibrated | 28 logits |
| temperature_scaling | 28 logits |
| adaptive_logits | 28 logits |
| adaptive_quality | 28 logits + 3 features |
| nuqta_ai | 28 logits + 4 features |

All adaptive methods use the same basic MLP architecture with 32 hidden neurons and one positive scalar temperature output.

The classifier remains frozen during calibration.

Calibration must preserve the predicted class.

## 10. Calibration API

Implemented in src/calibration.py:

- uncalibrated_softmax(logits)
- TemperatureScaling()
- fit_temperature(model, logits, labels)
- AdaptiveTemperatureScaling(num_classes, feature_dim, hidden_dim)
- fit_adaptive_temperature(model, logits, labels, features)
- model.predict_proba(logits, features)
- model.predict_temperature(logits, features)
- save_calibration_model(model, path)
- load_calibration_model(path, device)

The global TemperatureScaling model accepts logits only.

The adaptive models use feature_dim values of 0, 3, and 4.


### Calibration Pipeline API

Implemented in `src/pipeline.py`:

- `fit_all_methods(calibration_data, config, seed, device)`
- `save_all_models(models, checkpoint_dir, seed)`
- `load_all_models(checkpoint_dir, seed, device)`
- `predict_all_methods(models, data, return_logits=False)`
- `run_calibration_pipeline(config_path, seed, device)`

#### Backward-Compatible Prediction Interface

The default prediction interface remains unchanged:

```python
predictions = predict_all_methods(models, data)
```

To obtain both probabilities and scaled logits:

```python
predictions, scaled_logits = predict_all_methods(
    models,
    data,
    return_logits=True,
)
```

Both dictionaries contain the following method identifiers:

- uncalibrated
- temperature_scaling
- adaptive_logits
- adaptive_quality
- nuqta_ai

Each method returns a CPU tensor of shape `[N, 28]`
with float32 values for the standard project inputs.

Inference must not fit calibration models, update learned
parameters, or use ground-truth labels.

#### Pipeline Output Contract

The complete calibration pipeline returns:

| Key | Description |
|---|---|
| seed | Experiment seed |
| split | Evaluation split |
| sample_ids | Original sample identifiers |
| labels | Ground-truth class labels |
| corruption | Corruption names |
| severity | Corruption severity levels |
| predictions | Method-specific probabilities |
| scaled_logits | Method-specific scaled logits |
| training_logs | Calibration training diagnostics |

The predictions and scaled_logits dictionaries use identical
method identifiers and sample ordering.

For each method:

```python
probabilities = torch.softmax(
    scaled_logits[method],
    dim=-1,
)
```

For the uncalibrated method, the returned logits are the
original raw classifier logits.

For calibrated methods, the returned logits are the original
classifier logits divided by the corresponding positive
temperature.

The pipeline validates output shapes, finite values,
probability normalization, and predicted-class preservation.

## 11. Training Configuration

Random seeds:

- 42
- 123
- 2026

Adaptive calibration defaults:

- Optimizer: Adam.
- Learning rate: 0.001.
- Epochs: 50.
- Batch size: 128.
- Hidden dimension: 32.
- Loss: Negative Log-Likelihood.
- Minimum temperature: 0.0001.

Global temperature fitting:

- Optimizer: LBFGS.
- Learning rate: 0.01.
- Maximum iterations: 100.

Set random seeds before model initialization and training.

Use configs/default.yaml as the central configuration file.

Any changes must be documented before final test evaluation.

## 12. Checkpoint Structure

    checkpoints/
      seed_42/
        cnn.pt
        temperature_scaling.pt
        adaptive_logits.pt
        adaptive_quality.pt
        nuqta_ai.pt

Repeat for seeds 123 and 2026.

Uncalibrated Softmax does not require a checkpoint.

Do not commit datasets or model checkpoints to GitHub.

## 13. Evaluation Protocol

Required metrics:

- Accuracy.
- Expected Calibration Error (ECE), using 15 fixed-width confidence bins.
- Negative Log-Likelihood (NLL).
- Multiclass Brier Score.


### Numerically Stable Negative Log-Likelihood

Final experimental NLL must be computed directly from the
method-specific scaled logits using a numerically stable
cross-entropy or log-softmax implementation.

Example:

```python
import torch.nn.functional as F

nll = F.cross_entropy(
    output["scaled_logits"][method],
    output["labels"],
).item()
```

For condition-specific evaluation, apply the same sample mask
to the scaled logits, probabilities, and labels.

Use raw classifier logits for the uncalibrated baseline and
temperature-scaled logits for all calibrated methods.

Accuracy, ECE, and Brier Score use the corresponding
probabilities.

Probability clipping must not replace logits-based NLL in
the final comparative experiments.

Use the same NLL definition and numerical implementation
for all five methods and all experiment seeds.

Use the same test samples for all five methods.

Evaluate clean images and all defined corruption conditions.

Report individual seed results and mean ± standard deviation across three seeds.

Calibration must not change classification accuracy on the same samples.

Never tune model parameters or select hyperparameters using test results.

## 14. Results Format

Save detailed results to:

    results/tables/metrics_per_seed.csv

Required columns:

- method
- seed
- split
- corruption
- severity
- n_samples
- accuracy
- ece
- nll
- brier

Use fractions between 0 and 1 for accuracy and ECE in raw CSV files.

Save aggregated results to:

    results/tables/metrics_summary.csv

Save reliability diagrams and comparison figures to:

    results/figures/

Document metric definitions and aggregation conventions.

## 15. Required Source Files

    src/
      __init__.py
      dataset.py
      model.py
      train.py
      corruptions.py
      features.py
      calibration.py
      metrics.py
      evaluate.py
      alignment.py
      pipeline.py

    tests/
      test_dataset.py
      test_model.py
      test_corruptions.py
      test_features.py
      test_calibration.py
      test_metrics.py
      test_alignment.py
      test_pipeline.py
      test_integration.py

## 16. Git Workflow

- Maryam: feature/calibration
- Menna: feature/dataset-model
- Catherine: feature/quality-features
- Habiba: feature/evaluation

Each member must work on their assigned branch.

Use descriptive commits and reference the relevant GitHub issue.

Create pull requests targeting develop.

Run relevant unit tests before requesting review.

Do not push directly to main.

## 17. Integration Acceptance Criteria

- Dataset splits are reproducible and disjoint.
- Class mappings are consistent.
- All tensor shapes match this contract.
- Logits and features are aligned by sample identifiers.
- Temperatures are strictly positive.
- Probabilities are finite and sum to one.
- Predicted classes remain unchanged after calibration.
- Checkpoints reproduce model predictions.
- All five methods run through the evaluation pipeline.
- No test-data leakage occurs.
- Results are reproducible across the specified seeds.
- Scaled logits are finite and preserve the original predicted class.
- Probabilities match the Softmax of the corresponding scaled logits.
- All five methods expose scaled logits for stable NLL evaluation.
- Checkpoint restoration reproduces scaled logits and probabilities.
- The existing probability-only prediction API remains compatible.

## 18. Reproducibility

Each team member must document:

- Commands required to run their implementation.
- Dependencies and configuration settings.
- Random seeds.
- Dataset sources and citations.
- Hardware and execution time.
- Known limitations and failure cases.

Any proposed interface changes must be discussed with the integration owner before implementation.