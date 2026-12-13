"""Canonical AHCD v2 images and reproducible, source-ordered manifests."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CHARACTERS = tuple("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
CSV_DIR = Path("raw/ahcd/original/primary/Arabic Handwritten Characters Dataset CSV")
SEEDS = (42, 123, 2026)
PER_CLASS = {"train": 384, "validation": 48, "calibration": 48, "test": 120}


def _read_csv(path: Path, shape: tuple[int, int], low: int, high: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing AHCD source: {path}")
    try:
        values = np.loadtxt(path, delimiter=",", comments=None, ndmin=2)
    except ValueError as error:
        raise ValueError(f"Malformed AHCD CSV {path}: {error}") from error
    if values.shape != shape:
        raise ValueError(f"{path}: expected {shape}, got {values.shape}")
    if not (np.isfinite(values).all() and values.min() >= low
            and values.max() <= high and np.equal(values, np.floor(values)).all()):
        raise ValueError(f"{path}: expected integer values in [{low}, {high}]")
    return values.astype(np.uint8)


def _partition(data_dir: Path, partition: str):
    count = PER_CLASS["test"] if partition == "test" else sum(
        n for split, n in PER_CLASS.items() if split != "test"
    )
    size = count * len(CHARACTERS)
    base = data_dir / CSV_DIR
    prefix = "csv" + partition.title()
    labels = _read_csv(
        base / f"{prefix}Label {size}x1.csv", (size, 1), 1, len(CHARACTERS)
    ).ravel().astype(np.int64) - 1
    if not np.all(np.bincount(labels, minlength=len(CHARACTERS)) == count):
        raise ValueError(f"Expected {count} samples per class in {partition}")
    pixels = _read_csv(
        base / f"{prefix}Images {size}x1024.csv", (size, 1024), 0, 255
    )
    ids = [f"ahcd_{partition}_{i:05d}" for i in range(size)]
    return pixels, labels, ids


def _assign(labels: np.ndarray, seed: int) -> np.ndarray:
    """Shuffle only official training rows with an isolated random stream."""
    rng = np.random.Generator(np.random.PCG64(seed))
    splits = np.empty(len(labels), dtype=object)
    for label in range(len(CHARACTERS)):
        rows = rng.permutation(np.flatnonzero(labels == label))
        start = 0
        for name in ("train", "validation", "calibration"):
            end = start + PER_CLASS[name]
            splits[rows[start:end]] = name
            start = end
    return splits


def _prepare(data_dir: Path, seed: int, wanted: str | None = None):
    if seed not in SEEDS:
        raise ValueError(f"Unsupported experiment seed: {seed}")
    lines = ["sample_id,label,split\n"]
    subset = None
    for partition in ("train", "test"):
        pixels, labels, ids = _partition(data_dir, partition)
        if partition == "train":
            splits = _assign(labels, seed)
        else:
            splits = np.full(len(ids), "test")
        lines.extend(
            f"{sid},{label},{name}\n"
            for sid, label, name in zip(ids, labels, splits, strict=True)
        )
        if wanted is not None and (wanted == "test") == (partition == "test"):
            rows = np.flatnonzero(splits == wanted)
            subset = pixels[rows], labels[rows], [ids[i] for i in rows]
    return "".join(lines).encode("ascii"), subset


def create_dataset_splits(
    data_dir: str | Path, seed: int, output_dir: str | Path
) -> Path:
    """Write one UTF-8/LF manifest. An identical existing file is reusable."""
    content, _ = _prepare(Path(data_dir), seed)
    path = Path(output_dir) / f"seed_{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_bytes() != content:
            raise FileExistsError(f"Conflicting manifest, preserved {path}") from None
    return path


class AHCDDataset(Dataset):
    """Load a saved split. Validate every manifest row against the source and seed."""

    def __init__(self, data_dir: str | Path, seed: int, split: str):
        if split not in PER_CLASS:
            raise ValueError(f"Invalid AHCD split: {split}")
        root = Path(data_dir)
        expected, subset = _prepare(root, seed, split)
        path = root / "splits" / f"seed_{seed}.csv"
        # Exact comparison also rejects duplicate, missing and misassigned IDs.
        if path.read_bytes() != expected:
            raise ValueError(f"Invalid manifest for seed {seed}: {path}")
        pixels, labels, self.sample_ids = subset
        # MATLAB stores each individual image column-first.
        self._images = torch.from_numpy(pixels.reshape(-1, 1, 32, 32).swapaxes(2, 3))
        self._labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> dict:
        image = self._images[index].to(dtype=torch.float32).contiguous().div_(255)
        return {
            "image": image,
            "label": self._labels[index].clone(),
            "sample_id": self.sample_ids[index],
        }


def load_ahcd_split(data_dir: str | Path, seed: int, split: str) -> AHCDDataset:
    """Read data_dir/splits/seed_<seed>.csv and return the requested subset."""
    return AHCDDataset(data_dir, seed, split)
