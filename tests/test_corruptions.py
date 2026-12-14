import numpy as np
import pytest

from src.corruptions import apply_corruption, get_corruption_conditions

ALL = get_corruption_conditions("test")


def stroke():
    x = np.zeros((1, 32, 32), np.float32)
    x[0, 8:24, 14:18] = 1
    return x


def run(x, c, s, seed=42, sid="ahcd_train_00000"):
    return apply_corruption(x, c, s, seed, sid)


@pytest.mark.parametrize("c,s", ALL)
def test_contract(c, s):
    x = stroke()
    out = run(x, c, s)
    assert out.shape == (1, 32, 32) and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 1
    assert np.array_equal(x, stroke())
    np.random.seed(1)
    assert np.array_equal(out, run(x, c, s))  # no global RNG dependence
    assert np.array_equal(run(x, "clean", 0), x)


def test_noise_depends_on_identifiers_not_order():
    x = stroke()
    first = [run(x, "gaussian_noise", 2, sid=i) for i in ("a", "b")]
    second = [run(x, "gaussian_noise", 2, sid=i) for i in ("b", "a")]
    assert np.array_equal(first[0], second[1])
    assert not np.array_equal(first[0], first[1])
    assert not np.array_equal(first[0], run(x, "gaussian_noise", 2, seed=123, sid="a"))


@pytest.mark.parametrize("name", ["gaussian_blur", "low_contrast"])
def test_stronger_severity_reduces_variation(name):
    values = [run(stroke(), name, s).std() for s in (1, 2, 3)]
    assert values[0] > values[1] > values[2]


def test_noise_grows_with_severity():
    x = np.full((1, 32, 32), 0.5, np.float32)
    d = [np.abs(run(x, "gaussian_noise", s) - x).mean() for s in (1, 2, 3)]
    assert d[0] < d[1] < d[2]


def test_conditions():
    cal = get_corruption_conditions("calibration")
    assert len(cal) == 7 and len(ALL) == 10 and len(set(ALL)) == 10
    assert all(c != "low_contrast" for c, _ in cal)
    with pytest.raises(ValueError):
        get_corruption_conditions("train")


@pytest.mark.parametrize("x,c,s", [
    (stroke(), "clean", 1), (stroke(), "gaussian_blur", 0), (stroke(), "fog", 1),
    (stroke()[:, :16], "clean", 0), (stroke() * 2, "clean", 0),
    (np.full((32, 32), np.nan, np.float32), "clean", 0),
])
def test_invalid(x, c, s):
    with pytest.raises(ValueError):
        run(x, c, s)
