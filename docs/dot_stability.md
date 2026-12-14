# Arabic dot stability (issue #6)

A heuristic structural proxy, **not** an Arabic dot detector. Whether it improves
calibration is an open hypothesis until issue #8 results exist.

## Research motivation
Many Arabic letters share a main body and differ in the number or position of small dots:
ب ت ث, ج ح خ, د ذ, ر ز, س ش, ص ض, ط ظ, ع غ, ف ق. Blur, noise or low contrast can weaken
or merge these small parts while the body stays visible, and general quality features do not
describe them directly.

**Hypothesis (not yet tested):** how consistently dot-like components survive a change of
threshold carries information that helps temperature scaling beyond the logits and the three
quality features. The test is Adaptive Quality vs Nuqta-AI (issue #8).

This document separates the hypothesis (above), the implemented software (Method, API, Feature
caches), development observations on training images, and final results (none yet).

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

## API (`src/features.py`)
| Function | Returns |
|---|---|
| `compute_dot_stability(image)` | float32 scalar in [0,1] |
| `extract_batch_dot_features(images)` | float32 [N,1] |
| `extract_all_features(image)` | `{"quality_features": [3], "dot_features": [1]}` |
| `analyze_dot_stability(image)` | score plus masks, candidates and match counts (diagnostics only) |
| `create_foreground_mask`, `find_dot_candidates`, `match_dot_candidates` | helpers |

Input: float [1,32,32] or [32,32] in [0,1], taken after corruption and before CNN normalization.
Calibration input order: 28 logits, blur, noise, contrast, dot_stability.

## Configuration selection
All values are the starting parameters written in issue #6, used unchanged. They were checked on
synthetic shapes and training images; no threshold search was run and no calibration metric was
used. Before final experiments they are to be frozen in agreement with Maryam and used unchanged
for all seeds and conditions.

## Synthetic validation examples
A horizontal body of 24 x 6 px plus the parts listed. Each row is checked by
`test_synthetic_examples` in `tests/test_features.py`.

| Example | Candidates at 0.5 | Score |
|---|---|---|
| One 3x3 part, intensity 1.0 | 1 | 1.00 |
| Three 3x3 parts | 3 | 1.00 |
| Part of intensity 0.6 (lost at 0.7) | 1 | 0.67 |
| Part of intensity 0.4 (seen only at 0.3) | 0 | 0.50 |
| Part joined to the body at 0.3 by a faint bridge | 1 | 0.67 |
| Two isolated 1 px specks | 0 | 0.50 |
| Body only | 0 | 0.50 |
| Blank image | 0 | 0.50 |

## Status of the configuration
These are the values proposed in issue #6. They have **not** been tuned and are **not yet
frozen**; Maryam needs to approve them and the fallback.

## Per-letter development results (training split of seed 42, clean, 384 images each)
| Letter | % with a candidate | Mean score | Letter | % with a candidate | Mean score |
|---|---|---|---|---|---|
| ا | 1 | 0.501 | ض | 77 | 0.799 |
| ب | 76 | 0.766 | ط | 7 | 0.517 |
| ت | 91 | 0.828 | ظ | 84 | 0.807 |
| ث | 90 | 0.817 | ع | 3 | 0.503 |
| ج | 76 | 0.777 | غ | 80 | 0.823 |
| ح | 3 | 0.502 | ف | 76 | 0.778 |
| خ | 80 | 0.808 | ق | 89 | 0.843 |
| د | 1 | 0.500 | ك | 60 | 0.708 |
| ذ | 74 | 0.796 | ل | 1 | 0.501 |
| ر | 0 | 0.500 | م | 1 | 0.499 |
| ز | 78 | 0.787 | ن | 76 | 0.810 |
| س | 1 | 0.499 | ه | 0 | 0.500 |
| ش | 95 | 0.842 | و | 1 | 0.501 |
| ص | 1 | 0.502 | ي | 76 | 0.790 |

These rates use labels for diagnosis only. Kaf scores high for a dotless class, consistent
with its small inner mark.

## Behaviour under degradation (20 training images per letter, 560 per condition)
| Condition | Fallback rate | Mean score |
|---|---|---|
| clean 0 | 0.49 | 0.727 |
| gaussian_blur 1 | 0.49 | 0.679 |
| gaussian_blur 2 | 0.64 | 0.497 |
| gaussian_blur 3 | 0.80 | 0.470 |
| gaussian_noise 1 | 0.48 | 0.727 |
| gaussian_noise 2 | 0.50 | 0.721 |
| gaussian_noise 3 | 0.41 | 0.697 |

The score is not expected to change monotonically: noise can add or merge components.
See `results/figures/dot_stability_behavior.png`.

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

## Integration with classifier logits
`src/alignment.py` joins features and logits on (sample_id, corruption, severity), so row order
may differ. Matching identifiers do not prove identical pixels: compare `python -m src.fingerprints`
output with Menna. **Status: not yet verified, and logits are not yet available.**

## Software versions
| Package | Version used for the numbers in this document |
|---|---|
| Python | 3.12 |
| NumPy | 2.5.5 (project lock file: 2.4.6) |
| OpenCV | 5.1.0 |
| PyTorch | 2.15.0, CPU |
| OS | Linux |

Print yours: `python -c "import numpy, cv2, torch; print(numpy.__version__, cv2.__version__, torch.__version__)"`

## Reproduction
Needs the dataset and split files (docs/catherine_handover.md).

    python -m pytest tests/test_features.py tests/test_export_features.py -v
    python -m src.make_figures        # figures and example tables
    python -m src.export_features --seed 42 --split calibration   # validates before saving
    python -m src.fingerprints

## Known limitations
- A heuristic, validated only on 32 x 32 AHCD training images and synthetic shapes.
- Candidate rates show presence, not that each candidate is a true dot; no dot annotations exist.
- Fixed thresholds make the feature depend on stroke intensity and contrast.
