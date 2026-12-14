# Arabic dot stability (issue #6)

A heuristic structural proxy, **not** an Arabic dot detector. Whether it improves
calibration is an open hypothesis until issue #8 results exist.

## Method
1. F = I (AHCD strokes are bright on black). No per-image rescaling.
2. Masks M_t = F >= t for t in {0.3, 0.5, 0.7}; 8-connected components.
3. Candidate: not the largest component, 2 <= area <= 30, area <= 0.30 x largest area.
4. Match reference (t=0.5) candidates to t=0.3 and t=0.7 candidates. A pair is eligible if
   IoU >= 0.10 or centroid distance <= 2 px. Greedy one-to-one: larger IoU, then smaller
   distance, then component order.
5. s_i = (1 + m_low + m_high) / 3; score = mean(s_i). With no reference candidate, score = 0.5.

IoU = |A and B| / |A or B|; distance = Euclidean distance between centroids.
Output: float32 in [0,1]. Invalid or non-finite images raise ValueError.

## Status of the configuration
These are the values proposed in issue #6. They have **not** been tuned and are **not yet
frozen**; Maryam needs to approve them and the fallback.

## Observed on training images (seed 42, clean)
A reference candidate appears in about 74-95% of images of dotted letters (more for two or
three dots) and about 0-7% for most dotless letters. Kaf is an exception (about 60%),
consistent with its small inner mark. These rates use labels for diagnosis only.

## Failure cases (see results/figures/dot_stability_examples.png)
- A genuine dot of 1 px at t=0.5 is rejected by the area rule.
- A broken stroke piece is counted as a dot in a dotless letter.
- Dots merged with the body cannot be found; merged dots count as one.
- 0.5 is ambiguous: dotless letters and missed dots look the same, and about half of clean
  images take the fallback.
- Strong blur (sigma 1.5) pushes most images to the fallback.
- Strong noise barely changes the mean score, so it should not be read as a noise measure.

## Low contrast (follows from the formulas, not tuned)
With factor 0.25 the brightest possible pixel is mu + 0.25(1 - mu), below 0.5 for any mu < 1/3.
AHCD training means are at most about 0.17, so no reference candidate can exist and the feature
is the constant 0.5 at severity 3. At factor 0.50 only very bright pixels survive t = 0.5.
This limits what the structural ablation can show under low contrast. Do not change thresholds
in response to test calibration results.

## Feature caches
    python -m src.export_features --config configs/default.yaml --seed 42 --split calibration
    python -m src.export_features --config configs/default.yaml --seed 42 --split test
Repeat for seeds 123 and 2026. Each calibration archive has 9408 rows and each test archive
33600. Keys: sample_ids, quality_features [N,3], dot_features [N,1], corruption, severity,
labels, image_sha256. Export validates the full sample x condition grid before saving.
Requires `src/dataset.py` (PR #12) and the splits under `data/splits/`.

Alignment with logits, once they exist:
    from src.alignment import load_aligned_data
    load_aligned_data("data", 42, "calibration")

## Tests
    python -m pytest tests/test_features.py tests/test_export_features.py -v
