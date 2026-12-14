import numpy as np
import pytest

from src import features as F
from src.corruptions import apply_corruption


def canvas(*blocks):
    """Body plus blocks given as (row, col, height, width, value)."""
    x = np.zeros((32, 32), np.float32)
    x[18:24, 4:28] = 1
    for r, c, h, w, v in blocks:
        x[r:r + h, c:c + w] = v
    return x


@pytest.mark.parametrize("value", [0.0, 0.4, 1.0])
def test_constant_images(value):
    x = np.full((32, 32), value, np.float32)
    assert np.allclose(F.extract_quality_features(x), 0, atol=1e-6)
    assert F.compute_dot_stability(x) == 0.5


def test_quality_order_dtype_and_formula():
    x = canvas()
    q = F.extract_quality_features(x[None])
    assert q.shape == (3,) and q.dtype == np.float32
    assert q[0] == F.compute_blur_feature(x) and q[1] == F.compute_noise_feature(x)
    assert q[2] == np.float32(np.std(x.astype(np.float64)))
    assert F.extract_batch_quality_features(np.stack([x[None]] * 2)).shape == (2, 3)


def test_blur_lowers_sharpness_and_noise_raises_estimate():
    x = canvas()
    values = [F.compute_blur_feature(x)] + [
        F.compute_blur_feature(apply_corruption(x, "gaussian_blur", s, 42, "a"))
        for s in (1, 2, 3)]
    assert values == sorted(values, reverse=True)
    mid = np.full((32, 32), 0.5, np.float32)
    noise = [F.compute_noise_feature(apply_corruption(mid, "gaussian_noise", s, 42, "a"))
             for s in (1, 2, 3)]
    assert 0 < noise[0] < noise[1] < noise[2]


@pytest.mark.parametrize("value,expected", [(1.0, 1.0), (0.6, 2 / 3), (0.5, 2 / 3)])
def test_dot_scores(value, expected):
    score = F.compute_dot_stability(canvas((8, 14, 3, 3, value)))
    assert score.dtype == np.float32 and score == pytest.approx(expected)


def test_dot_only_at_reference_and_averaging():
    # A faint bridge joins the dot to the body at 0.3; it vanishes at 0.7.
    weak = canvas((8, 14, 3, 3, 0.6), (11, 15, 7, 1, 0.4))
    assert F.compute_dot_stability(weak) == pytest.approx(1 / 3)
    two = canvas((8, 8, 3, 3, 1.0), (8, 20, 3, 3, 0.6))
    assert F.compute_dot_stability(two) == pytest.approx(5 / 6)


@pytest.mark.parametrize("block", [
    (8, 14, 1, 1, 1.0),    # below minimum area
    (2, 2, 7, 7, 1.0),     # above 30 px
])
def test_area_rules(block):
    assert F.find_dot_candidates(F.create_foreground_mask(canvas(block), 0.5)) == []


def test_ratio_rule_and_body_exclusion():
    x = np.zeros((32, 32), np.float32)
    x[2:6, 2:7] = 1      # 20 px body
    x[20:23, 20:23] = 1  # 9 px: ratio 0.45
    assert F.find_dot_candidates(F.create_foreground_mask(x, 0.5)) == []


def test_matching_one_to_one():
    one = F.find_dot_candidates(F.create_foreground_mask(canvas((8, 14, 2, 2, 1.0)), 0.5))
    far = F.find_dot_candidates(F.create_foreground_mask(canvas((2, 2, 2, 2, 1.0)), 0.5))
    assert F.match_dot_candidates(one, one) == {0: 0}
    assert F.match_dot_candidates(one + one, one) == {0: 0}
    assert F.match_dot_candidates(one, far) == {}
    assert F.match_dot_candidates([], one) == {}


def test_dot_batch_and_input_unchanged():
    x = canvas((8, 14, 3, 3, 1.0))
    before = x.copy()
    batch = F.extract_batch_dot_features(np.stack([x[None], x[None]]))
    assert batch.shape == (2, 1) and batch.dtype == np.float32
    assert np.array_equal(x, before)
    with pytest.raises(ValueError):
        F.compute_dot_stability(x * np.nan)


# Synthetic validation examples from issue #6 section 17 (documented in docs/dot_stability.md).
SYNTHETIC = {
    "one small component": (canvas((8, 14, 3, 3, 1.0)), 1, 1.0),
    "three small components": (canvas((8, 6, 3, 3, 1.0), (8, 14, 3, 3, 1.0),
                                      (8, 22, 3, 3, 1.0)), 3, 1.0),
    "lost at 0.7": (canvas((8, 14, 3, 3, 0.6)), 1, 2 / 3),
    "visible only at 0.3": (canvas((8, 14, 3, 3, 0.4)), 0, 0.5),
    "joined to body at 0.3": (canvas((8, 14, 3, 3, 1.0), (11, 15, 7, 1, 0.4)), 1, 2 / 3),
    "isolated 1 px specks": (canvas((3, 3, 1, 1, 1.0), (10, 25, 1, 1, 1.0)), 0, 0.5),
    "body only": (canvas(), 0, 0.5),
    "blank": (np.zeros((32, 32), np.float32), 0, 0.5),
}


@pytest.mark.parametrize("name", SYNTHETIC)
def test_synthetic_examples(name):
    image, count, score = SYNTHETIC[name]
    result = F.analyze_dot_stability(image)
    assert result["reference_candidate_count"] == count
    assert result["dot_stability"] == pytest.approx(score)
