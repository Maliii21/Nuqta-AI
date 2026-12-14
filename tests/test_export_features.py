import numpy as np
import pytest
import yaml

from src import export_features as E
from src.alignment import load_aligned_data

IDS = ["ahcd_train_00000", "ahcd_train_00001"]


@pytest.fixture
def config(tmp_path, monkeypatch):
    def fake(data_dir, seed, split):
        image = np.zeros((1, 32, 32), np.float32)
        image[0, 18:24, 4:28] = 1
        return [{"image": image, "label": i, "sample_id": s} for i, s in enumerate(IDS)]
    monkeypatch.setattr(E, "load_split", fake)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"paths": {"data": str(tmp_path)}}))
    return path


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


@pytest.mark.parametrize("split,count", [("calibration", 7), ("test", 10)])
def test_export(config, split, count):
    data = read(E.export_features(config, 42, split))
    assert data["quality_features"].shape == (2 * count, 3)
    assert data["dot_features"].shape == (2 * count, 1)
    assert set(data["sample_ids"]) == set(IDS)
    assert ("low_contrast" in data["corruption"]) == (split == "test")
    E.validate_feature_archive(data, IDS, split)


@pytest.mark.parametrize("damage", ["duplicate", "missing", "nan", "range"])
def test_rejects_damage(config, damage):
    data = read(E.export_features(config, 42, "test"))
    if damage == "duplicate":
        data = {k: np.concatenate([v, v[:1]]) for k, v in data.items()}
    elif damage == "missing":
        data = {k: v[1:] for k, v in data.items()}
    elif damage == "nan":
        data["quality_features"][0, 0] = np.nan
    else:
        data["dot_features"][0, 0] = 2
    with pytest.raises(ValueError):
        E.validate_feature_archive(data, IDS, "test")


def test_alignment_with_logits(config, tmp_path):
    data = read(E.export_features(config, 42, "calibration"))
    order = np.arange(len(data["labels"]))[::-1]
    folder = tmp_path / "logits" / "seed_42"
    folder.mkdir(parents=True)
    np.savez_compressed(
        folder / "calibration.npz",
        logits=np.zeros((len(order), 28), np.float32),
        **{k: data[k][order] for k in ("sample_ids", "labels", "corruption", "severity")})
    aligned = load_aligned_data(tmp_path, 42, "calibration")
    assert aligned["combined_features"].shape == (14, 4)
    assert np.array_equal(aligned["dot_features"].numpy(), data["dot_features"][order])
