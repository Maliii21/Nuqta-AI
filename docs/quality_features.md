# Corruptions and general quality features (issue #5)

## Representation
float32 `[1,32,32]` in [0,1], bright strokes on black, orientation as returned by
`src/dataset.py`. No resizing or normalization. Inputs are never modified.

## API
    apply_corruption(image, corruption, severity, experiment_seed, sample_id)  # -> [1,32,32]
    get_corruption_conditions("calibration" | "test")                          # 7 | 10
    extract_quality_features(image)                                            # [3]
    extract_batch_quality_features(images)                                     # [N,3]

## Corruptions (parameters live in `src/corruptions.SEVERITY`)
| Name | Definition | 1 | 2 | 3 |
|---|---|---|---|---|
| gaussian_blur | cv2.GaussianBlur, ksize=(0,0), BORDER_REFLECT_101; sigma | 0.5 | 1.0 | 1.5 |
| gaussian_noise | clip(I + N(0, sigma^2)); sigma | 0.05 | 0.10 | 0.20 |
| low_contrast | clip(mu + a(I - mu)); a | 0.75 | 0.50 | 0.25 |

`clean` accepts severity 0 only. Low contrast is test-only.

Noise seed: first 8 bytes (little-endian) of SHA-256 of the compact JSON
`[experiment_seed, sample_id, corruption, severity]`, used with `numpy.random.default_rng`.

## Features, in order
1. **blur**: variance of `cv2.Laplacian(ksize=1, BORDER_REFLECT_101)`. Higher is sharper.
2. **noise**: `median(|R - median(R)|) / 0.67448975`, R = filter2D with `0.5*[[1,-1],[-1,1]]`, border pixels dropped.
3. **contrast**: intensity standard deviation.

Values are raw; `src/calibration.py` standardizes them on calibration data.

## Behaviour on training images (seed 42, 20 per class)
See `results/tables/quality_feature_examples.csv` and `results/figures/quality_feature_behavior.png`.

## Limitations
- The noise proxy is 0 on clean images because most AHCD pixels are exactly 0, and it is not the true noise sigma.
- Noise raises the blur feature, so it is not a pure sharpness measure.
- Contrast depends on stroke thickness and foreground share.

## Consistency check with the CNN pipeline
Run `python -m src.fingerprints` on both machines; all lines must match.
Feature archives also store `image_sha256` per row. **Status: not yet verified on Menna's machine.**

## Reproduce
    python -m pytest tests/test_corruptions.py tests/test_features.py -v
    python -m src.make_figures
Checked with Python 3.12, NumPy 2.5.5, OpenCV 5.1.0, PyTorch 2.15.0 (CPU, Linux).
The project lock file pins NumPy 2.4.6.
