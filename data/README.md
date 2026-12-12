# Dataset

Nuqta-AI uses the Arabic Handwritten Characters Dataset (AHCD)
for handwritten Arabic character recognition and confidence calibration.

## Dataset Specifications

- Number of classes: 28
- Image size: 32 x 32
- Image channels: Grayscale
- Training samples: 13,440
- Official test samples: 3,360

## Data Splitting

The official training set will be divided into:

- Training: 80%
- Validation: 10%
- Calibration: 10%

The official test set remains separate and is used only
for final evaluation.

## Experimental Protocol

- Train the CNN using the training split.
- Select classifier checkpoints using the validation split.
- Freeze the trained classifier before calibration.
- Fit calibration methods using the calibration split.
- Use development data for hyperparameter selection.
- Never use the test set for training or tuning.
- Evaluate clean and corrupted test images.
- Keep low-contrast corruption unseen during calibration fitting.

## Storage Policy

Raw datasets and large generated files must not be
committed to GitHub.

## Dataset Source

The official download link, citation, license, and
preprocessing instructions will be documented here
by the dataset owner before experiments.
