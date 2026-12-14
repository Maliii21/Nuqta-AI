"""Image-quality features (issue #5) and Arabic dot stability (issue #6).

All features use the observed image only: no labels, clean reference or
corruption metadata. Raw values are returned; calibration.py standardizes them.
"""

import cv2
import numpy as np

from src.corruptions import to_image_2d

NOISE_KERNEL = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.float32)

# Dot stability configuration (proposed in issue #6; freeze before final runs).
# Polarity: AHCD strokes are bright on black, so foreground F = I.
THRESHOLDS = (0.3, 0.5, 0.7)
MIN_DOT_AREA = 2
MAX_DOT_AREA = 30
MAX_BODY_AREA_RATIO = 0.30
MIN_IOU = 0.10
MAX_CENTROID_DISTANCE = 2.0
NO_CANDIDATE_VALUE = 0.5


# ---------------------------------------------------------------- quality ----
def compute_blur_feature(image) -> np.float32:
    """Variance of the Laplacian (higher means sharper)."""
    lap = cv2.Laplacian(to_image_2d(image), cv2.CV_32F, ksize=1,
                        borderType=cv2.BORDER_REFLECT_101)
    return np.float32(np.var(lap, dtype=np.float64))


def compute_noise_feature(image) -> np.float32:
    """MAD of the diagonal high-pass response divided by 0.67448975."""
    residual = cv2.filter2D(to_image_2d(image), cv2.CV_32F, NOISE_KERNEL,
                            borderType=cv2.BORDER_REFLECT_101)[1:-1, 1:-1]
    mad = np.median(np.abs(residual - np.median(residual)))
    return np.float32(mad / 0.67448975)


def compute_contrast_feature(image) -> np.float32:
    """Standard deviation of pixel intensities."""
    x = to_image_2d(image)
    if x.min() == x.max():
        return np.float32(0.0)
    return np.float32(np.std(x, dtype=np.float64))


def extract_quality_features(image) -> np.ndarray:
    """[blur, noise, contrast] as float32."""
    return np.array([compute_blur_feature(image), compute_noise_feature(image),
                     compute_contrast_feature(image)], dtype=np.float32)


# ---------------------------------------------------------- dot stability ----
def create_foreground_mask(image, threshold: float) -> np.ndarray:
    return (to_image_2d(image) >= np.float32(threshold)).astype(np.uint8)


def find_dot_candidates(mask: np.ndarray) -> list[dict]:
    """Small components other than the largest one (8-connectivity)."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    if count <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    body = 1 + int(np.argmax(areas))  # ties: first label in scan order
    body_area = int(stats[body, cv2.CC_STAT_AREA])
    candidates = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if (label != body and MIN_DOT_AREA <= area <= MAX_DOT_AREA
                and area <= MAX_BODY_AREA_RATIO * body_area):
            candidates.append({
                "id": label,
                "area": area,
                "bbox": tuple(int(v) for v in stats[label, :4]),
                "centroid": (float(centroids[label, 0]), float(centroids[label, 1])),
                "mask": labels == label,
            })
    return candidates


def match_dot_candidates(reference: list[dict], candidates: list[dict]) -> dict[int, int]:
    """Greedy one-to-one matching; returns {reference index: candidate index}.

    Eligible if IoU >= 0.10 OR centroid distance <= 2 px. Order of preference:
    larger IoU, smaller distance, then component order.
    """
    pairs = []
    for i, ref in enumerate(reference):
        for j, other in enumerate(candidates):
            union = np.logical_or(ref["mask"], other["mask"]).sum()
            iou = float(np.logical_and(ref["mask"], other["mask"]).sum() / union)
            distance = float(np.hypot(ref["centroid"][0] - other["centroid"][0],
                                      ref["centroid"][1] - other["centroid"][1]))
            if iou >= MIN_IOU or distance <= MAX_CENTROID_DISTANCE:
                pairs.append((-iou, distance, i, j))
    matches, used = {}, set()
    for _, _, i, j in sorted(pairs):
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def analyze_dot_stability(image) -> dict:
    """Score plus diagnostics. Diagnostics are not calibration inputs."""
    x = to_image_2d(image)
    masks = [create_foreground_mask(x, t) for t in THRESHOLDS]
    low, ref, high = (find_dot_candidates(m) for m in masks)
    low_matches = match_dot_candidates(ref, low)
    high_matches = match_dot_candidates(ref, high)
    k = len(ref)
    score = (NO_CANDIDATE_VALUE if k == 0
             else (k + len(low_matches) + len(high_matches)) / (3 * k))
    return {
        "masks": masks,
        "candidates": ref,
        "reference_candidate_count": k,
        "low_threshold_matches": len(low_matches),
        "high_threshold_matches": len(high_matches),
        "fallback_used": k == 0,
        "dot_stability": np.float32(score),
    }


def compute_dot_stability(image) -> np.float32:
    return analyze_dot_stability(image)["dot_stability"]


# ------------------------------------------------------------ batch / all ----
def extract_batch_quality_features(images) -> np.ndarray:
    rows = [extract_quality_features(image) for image in images]
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), 3)


def extract_batch_dot_features(images) -> np.ndarray:
    rows = [compute_dot_stability(image) for image in images]
    return np.asarray(rows, dtype=np.float32).reshape(len(rows), 1)


def extract_all_features(image) -> dict:
    return {
        "quality_features": extract_quality_features(image),
        "dot_features": np.array([compute_dot_stability(image)], dtype=np.float32),
    }
