"""Small balanced fixtures with the same 28 classes and 32x32 pixel layout."""

import csv

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src import dataset as ahcd


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ahcd, "PER_CLASS", dict(train=8, validation=1, calibration=1, test=2)
    )
    folder = tmp_path / ahcd.CSV_DIR
    folder.mkdir(parents=True)
    for name, count in [("Train", 280), ("Test", 56)]:
        images = np.zeros((count, 1024), dtype=int)
        # Pixel (2,5) has column-major offset 162. Row zero stays blank.
        images[1:, 162] = np.arange(1, count) % 254 + 1
        images[1:, 1] = 255
        np.savetxt(folder / f"csv{name}Images {count}x1024.csv",
                   images, fmt="%d", delimiter=",")
        np.savetxt(folder / f"csv{name}Label {count}x1.csv",
                   np.arange(count) % 28 + 1, fmt="%d")
    return tmp_path


def generate(root, seed=42):
    return ahcd.create_dataset_splits(root, seed, root / "splits")


def test_image_contract(source):
    generate(source)
    ds = ahcd.load_ahcd_split(source, 42, "test")
    assert ahcd.CHARACTERS == tuple("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
    assert ds[0]["sample_id"] == "ahcd_test_00000"
    assert torch.count_nonzero(ds[0]["image"]) == 0
    item = ds[27]
    assert set(item) == {"image", "label", "sample_id"}
    assert item["sample_id"] == "ahcd_test_00027"
    assert item["label"].dtype == torch.int64 and item["label"].ndim == 0
    assert item["label"].item() == 27
    image = item["image"]
    assert image.dtype == torch.float32 and image.shape == (1, 32, 32)
    assert image[0, 2, 5].item() == pytest.approx(28 / 255)
    assert image[0, 5, 2] == 0 and image[0, 1, 0] == 1
    image.zero_()
    item["label"].zero_()
    assert ds[27]["image"].max() == 1 and ds[27]["label"] == 27


def test_manifests(source):
    expected = {f"ahcd_train_{i:05d}" for i in range(280)}
    test = {f"ahcd_test_{i:05d}" for i in range(56)}
    assignments = []
    for seed in (42, 123, 2026):
        path = generate(source, seed)
        assert generate(source, seed) == path
        other = ahcd.create_dataset_splits(source, seed, source / "again")
        assert path.read_bytes() == other.read_bytes()
        assert b"\r" not in path.read_bytes()
        with path.open() as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == ["sample_id", "label", "split"]
            rows = list(reader)
        ids = {row["sample_id"]: row["split"] for row in rows}
        assert len(rows) == len(ids) == 336
        assert ids.keys() == expected | test
        assert {k for k, v in ids.items() if v == "test"} == test
        assert ids not in assignments
        assignments.append(ids)
        for name, count in ahcd.PER_CLASS.items():
            labels = [int(r["label"]) for r in rows if r["split"] == name]
            assert sorted(labels) == sorted(list(range(28)) * count)


def test_shuffled_batches(source):
    generate(source)
    seen = set()
    for split in ahcd.PER_CLASS:
        dataset = ahcd.AHCDDataset(source, 42, split)
        for batch in DataLoader(dataset, batch_size=13, shuffle=True):
            images, labels = batch["image"], batch["label"]
            assert images.shape == (len(labels), 1, 32, 32)
            assert labels.ndim == 1
            for sid, x, y in zip(batch["sample_id"], images, labels, strict=True):
                assert sid not in seen
                seen.add(sid)
                i = int(sid.rsplit("_", 1)[1])
                assert y == i % 28
                expected = (i % 254 + 1) / 255 if i else 0
                assert x[0, 2, 5].item() == pytest.approx(expected)
    assert len(seen) == 336


@pytest.mark.parametrize("change", ["duplicate", "missing", "label", "split"])
def test_corrupt_manifest_preserved(source, change):
    path = generate(source)
    lines = path.read_text().splitlines()
    if change == "duplicate":
        lines[2] = lines[1]
    elif change == "missing":
        lines.pop()
    elif change == "label":
        lines[1] = lines[1].replace(",0,", ",1,")
    else:
        lines[-1] = lines[-1].replace(",test", ",train")
    bad = ("\n".join(lines) + "\n").encode()
    path.write_bytes(bad)
    with pytest.raises(ValueError, match="manifest"):
        ahcd.load_ahcd_split(source, 42, "train")
    with pytest.raises(FileExistsError, match="Conflicting"):
        generate(source)
    assert path.read_bytes() == bad


@pytest.mark.parametrize("value", ["-1", "256", "NaN", "inf", "0.5", "broken", ""])
def test_invalid_pixels(source, value):
    path = source / ahcd.CSV_DIR / "csvTestImages 56x1024.csv"
    path.write_text(value + path.read_text()[1:])
    with pytest.raises(ValueError, match="csvTestImages"):
        generate(source)


@pytest.mark.parametrize("value", ["0", "29", "1.5", "2", "label"])
def test_invalid_labels(source, value):
    path = source / ahcd.CSV_DIR / "csvTrainLabel 280x1.csv"
    path.write_text(value + path.read_text()[1:])
    with pytest.raises(ValueError):
        generate(source)


@pytest.mark.parametrize("shape", [(56, 1023), (55, 1024)])
def test_invalid_dimensions(source, shape):
    path = source / ahcd.CSV_DIR / "csvTestImages 56x1024.csv"
    np.savetxt(path, np.zeros(shape), delimiter=",", fmt="%d")
    with pytest.raises(ValueError, match="expected"):
        generate(source)


def test_missing_or_invalid_inputs(source):
    with pytest.raises(ValueError, match="split"):
        ahcd.load_ahcd_split(source, 42, "val")
    with pytest.raises(ValueError, match="seed"):
        generate(source, 99)
    with pytest.raises(FileNotFoundError, match="seed_42"):
        ahcd.load_ahcd_split(source, 42, "train")
    with pytest.raises(FileNotFoundError, match="Missing AHCD"):
        generate(source / "absent")
