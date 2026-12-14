"""Corrupted-pixel fingerprints to compare with Menna: python -m src.fingerprints

One SHA-256 per seed and condition over the first 50 test images.
"""
import hashlib

from src.corruptions import apply_corruption, get_corruption_conditions
from src.dataset import load_ahcd_split
from src.pipeline import load_config


def main() -> None:
    root = load_config("configs/default.yaml")["paths"]["data"]
    for seed in (42, 123, 2026):
        dataset = load_ahcd_split(root, seed, "test")
        items = [dataset[i] for i in range(50)]
        for name, severity in get_corruption_conditions("test"):
            digest = hashlib.sha256()
            for item in items:
                digest.update(apply_corruption(
                    item["image"], name, severity, seed, item["sample_id"]).tobytes())
            print(seed, name, severity, digest.hexdigest())


if __name__ == "__main__":
    main()
