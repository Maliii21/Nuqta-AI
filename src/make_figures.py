"""Figures and example tables from TRAINING images only: python -m src.make_figures"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.corruptions import apply_corruption
from src.dataset import load_ahcd_split
from src.features import (THRESHOLDS, analyze_dot_stability, extract_quality_features,
                          find_dot_candidates, match_dot_candidates)
from src.pipeline import load_config

SEED = 42
FIGURES, TABLES = Path("results/figures"), Path("results/tables")
# class index -> label: dotless, one, two, three dots, similar bodies
LETTERS = {5: "Hah (0 dots)", 4: "Jeem (1)", 2: "Teh (2)", 3: "Theh (3)", 1: "Beh (1)"}
NAMES = ("gaussian_blur", "gaussian_noise", "low_contrast")


def show(axis, image, title=""):
    axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axis.set_title(title, fontsize=7)
    axis.set_xticks([])
    axis.set_yticks([])


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=300)
    plt.close(figure)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    data = load_ahcd_split(load_config("configs/default.yaml")["paths"]["data"], SEED, "train")
    by_class = {c: np.flatnonzero(data._labels.numpy() == c) for c in range(28)}

    fig, axes = plt.subplots(len(LETTERS) * 3, 4, figsize=(4.5, 16))
    for li, (label, letter) in enumerate(LETTERS.items()):
        item = data[int(by_class[label][0])]
        for ni, name in enumerate(NAMES):
            for severity in range(4):
                image = apply_corruption(item["image"], name if severity else "clean",
                                         severity, SEED, item["sample_id"])[0]
                title = f"{letter}\n{name} {severity}" if severity else f"{letter} clean"
                show(axes[li * 3 + ni, severity], image, title)
    save(fig, "corruption_examples.png")

    # Feature behaviour on 20 training images per class.
    rows = []
    for index in np.concatenate([by_class[c][:20] for c in range(28)]):
        item = data[int(index)]
        conditions = [("clean", 0)] + [(n, s) for n in NAMES for s in (1, 2, 3)]
        for name, severity in conditions:
            image = apply_corruption(item["image"], name, severity, SEED, item["sample_id"])
            blur, noise, contrast = extract_quality_features(image)
            row = dict(sample_id=item["sample_id"], seed=SEED, corruption=name,
                       severity=severity, blur=blur, noise=noise, contrast=contrast)
            if name != "low_contrast":  # dot behaviour waits until the config is frozen
                result = analyze_dot_stability(image)
                row.update({k: result[k] for k in (
                    "reference_candidate_count", "low_threshold_matches",
                    "high_threshold_matches", "fallback_used", "dot_stability")})
            rows.append(row)
    table = pd.DataFrame(rows)
    base = ["sample_id", "seed", "corruption", "severity"]
    table[base + ["blur", "noise", "contrast"]].to_csv(
        TABLES / "quality_feature_examples.csv", index=False)
    dot = table[table.corruption != "low_contrast"]
    dot.drop(columns=["blur", "noise", "contrast"]).to_csv(
        TABLES / "dot_stability_examples.csv", index=False)

    def curve(frame, name, column):
        part = frame[(frame.corruption == name) | (frame.corruption == "clean")]
        return part.groupby("severity")[column].mean()

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for axis, column in zip(axes, ("blur", "noise", "contrast")):
        for name in NAMES:
            axis.plot(curve(table, name, column), marker="o", label=name)
        axis.set_title(f"mean {column} feature")
        axis.set_xlabel("severity")
    axes[0].legend(fontsize=7)
    save(fig, "quality_feature_behavior.png")

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    dot = dot.astype({"fallback_used": float, "dot_stability": float})
    for axis, column in zip(axes, ("dot_stability", "fallback_used")):
        for name in NAMES[:2]:
            axis.plot(curve(dot, name, column), marker="o", label=name)
        axis.set_title("mean dot stability" if column == "dot_stability" else "fallback rate")
        axis.set_xlabel("severity")
        axis.set_ylim(0, 1)
    axes[0].legend(fontsize=7)
    save(fig, "dot_stability_behavior.png")

    # Success and failure cases, chosen by rule from training images.
    def first(label, wanted):
        for index in by_class[label]:
            if wanted(analyze_dot_stability(data[int(index)]["image"])):
                return int(index)
        return int(by_class[label][0])

    cases = [
        ("one dot found", first(4, lambda r: r["reference_candidate_count"] == 1
                                and r["dot_stability"] == 1)),
        ("three dots found", first(3, lambda r: r["reference_candidate_count"] == 3)),
        ("partly stable", first(1, lambda r: not r["fallback_used"]
                                and r["dot_stability"] < 0.7)),
        ("dotted, missed", first(1, lambda r: r["fallback_used"])),
        ("dotless, fallback", first(5, lambda r: r["fallback_used"])),
        ("dotless, false hit", first(5, lambda r: not r["fallback_used"])),
    ]
    fig, axes = plt.subplots(len(cases), 4, figsize=(5, 1.4 * len(cases)))
    for row, (title, index) in enumerate(cases):
        image = data[index]["image"].numpy()[0]
        result = analyze_dot_stability(image)
        show(axes[row, 0], image, f"{title}\nscore {result['dot_stability']:.2f}")
        for column, (threshold, mask) in enumerate(zip(THRESHOLDS, result["masks"]), 1):
            show(axes[row, column], mask, f"t = {threshold}")
        low, high = (find_dot_candidates(result["masks"][i]) for i in (0, 2))
        reference = result["candidates"]
        boxes = [(2, c, "red") for c in reference]
        for column, others in ((1, low), (3, high)):
            matched = set(match_dot_candidates(reference, others).values())
            boxes += [(column, c, "lime" if j in matched else "orange")
                      for j, c in enumerate(others)]
        for column, candidate, colour in boxes:
            x, y, w, h = candidate["bbox"]
            axes[row, column].add_patch(plt.Rectangle(
                (x - 0.5, y - 0.5), w, h, fill=False, edgecolor=colour))
    fig.suptitle("red: reference candidate, green: matched, orange: unmatched", fontsize=7)
    save(fig, "dot_stability_examples.png")

    summary = table.groupby(["corruption", "severity"])[["blur", "noise", "contrast"]].mean()
    print(summary.round(4))


if __name__ == "__main__":
    main()
