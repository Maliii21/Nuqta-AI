# Catherine’s AHCD handover

Use this guide for [corruptions and quality features (#5)](https://github.com/Maliii21/Nuqta-AI/issues/5)
and [dot stability and feature caches (#6)](https://github.com/Maliii21/Nuqta-AI/issues/6).
The goal is to reproduce Menna’s three manifests locally and give both pipelines
identical input pixels. You can start before the CNN checkpoints exist.

## 1. Check your checkout and environment

Work on `feature/quality-features` after the dataset PR has been merged into
`develop` and you have integrated that revision. Confirm that your checkout
contains [the shared loader](../src/dataset.py), [dataset tests](../tests/test_dataset.py)
and [configuration](../configs/default.yaml). If the loader is missing, check
the dataset PR status before proceeding. Keep one shared implementation.

Run all commands from the **repository root** in an activated project environment.
Follow the [project setup](../README.md) and use the [CPU lock](../requirements-lock-cpu.txt)
for reference versions. The verified Windows run used Python 3.12.7, NumPy 2.4.6,
PyTorch 2.15.0+cpu and OpenCV 5.1.0.95. Record your versions for pixel comparisons.

```shell
git status -sb
python -m pip check
python -c "import sys,numpy,torch,cv2,yaml; from src import dataset; print(sys.version, numpy.__version__, torch.__version__, cv2.__version__, dataset.__file__)"
python -m pytest -q tests/test_dataset.py --basetemp=.venv/pytest-catherine-ahcd -o cache_dir=.venv/pytest-catherine-cache
python -c "from pathlib import Path; Path('data/raw/ahcd/source').mkdir(parents=True, exist_ok=True)"
```

The 22 synthetic tests run without AHCD. Reserve the pytest temporary path for
tests only because pytest clears it on reuse. Adjust the two temporary paths
if your writable environment directory has another name.

## 2. Download the author’s release

Get [Mohamed Loey’s AHCD v2](https://www.kaggle.com/datasets/mloey1/ahcd1/versions/2)
using the [version-specific ZIP download](https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1?datasetVersionNumber=2).
Sign in through Kaggle if prompted. Save the unchanged 25,159,080-byte ZIP as
`data/raw/ahcd/source/ahcd_v2.zip`. Leave HTTPS verification enabled.

**Skip Extract All.** Windows can merge folders that differ only in case.
The script below extracts just four named grayscale CSVs from the primary
directory. It skips duplicate trees, root copies, binary PNGs and the MATLAB
file. For full archival extraction see [dataset reproduction](../data/README.md).
Use only one extraction approach.

The local SHA-256 references below cover the ZIP, four CSVs and three manifests.
They were measured during project verification. Kaggle provided no SHA-256.
If a hash fails, stop and check the version, download and existing files.
Preserve conflicts for review. Never edit the manifests in a spreadsheet.

## 3. Recreate and verify all three manifests

Save **only the following Python block** as `data/verify_ahcd_local.py` in
your clone. This helper lives under the ignored data directory. It uses the
shared loader and default data root and requires no handover files from Menna.

```python
import hashlib
from pathlib import Path
from zipfile import ZipFile

from src.dataset import CSV_DIR, create_dataset_splits, load_ahcd_split
from src.pipeline import load_config

config = load_config("configs/default.yaml")
root = Path(config["paths"]["data"])
archive = root / "raw/ahcd/source/ahcd_v2.zip"
zip_sha = "d658730d82932ed04db10f086ffffde635ac3c0decf3ee238251c4577d59640c"
sources = {
    "csvTrainImages 13440x1024.csv": "328410850804504aef3828ff81d0baa8011f6895a3bf5714a4c15edca63f0135",
    "csvTrainLabel 13440x1.csv": "8f6cf1e4186c9a0aaaa8bc2db1d53866382d4337093279195d092fea6332e55d",
    "csvTestImages 3360x1024.csv": "6505ed3d46e39cea39131e6592d3a6c765eeb7d843fa96a0b802807e9a365062",
    "csvTestLabel 3360x1.csv": "df2b7b16e908306c2e2958a38bee85396cc765736fb3205a0d7923bed69af4e4",
}
manifests = {
    42: "44a1f47edac248b6b9a5e50e96722e9c9a1735a9d1dbb69bc0434bc33f7dfc71",
    123: "17af06b330fd8b3ff67a6b0743739b51a5492da7b68b83051712df96643e894b",
    2026: "82a565eb6e1be488937fd6e4b59f95be18c273ff3e9ce7de13cbccd79aa83c61",
}


def verify(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}, got {actual}")
    print("OK", path, actual)


verify(archive, zip_sha)
folder = root / CSV_DIR
folder.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as source:
    if source.testzip() is not None:
        raise ValueError("ZIP CRC failed")
    for name, sha in sources.items():
        path = folder / name
        if not path.exists():
            content = source.read(f"{CSV_DIR.name}/{name}")
            if hashlib.sha256(content).hexdigest() != sha:
                raise ValueError(f"Unexpected ZIP member {name}")
            with path.open("xb") as output:
                output.write(content)
        verify(path, sha)

if config["seeds"] != list(manifests):
    raise ValueError("Check experiment seeds in configs/default.yaml")
sizes = {"train": 10752, "validation": 1344, "calibration": 1344, "test": 3360}
for seed, sha in manifests.items():
    path = create_dataset_splits(root, seed, root / "splits")
    verify(path, sha)
    for split, size in sizes.items():
        ds = load_ahcd_split(root, seed, split)
        if len(ds) != size:
            raise ValueError(f"Unexpected size for {seed} {split}")
print("PASS all 3 manifests and 12 subsets")
```

Use this invocation so Python can import the project from the repository root.

```shell
python -c "import runpy; runpy.run_path('data/verify_ahcd_local.py')"
git status -sb
```

Expect eight `OK` lines and `PASS all 3 manifests and 12 subsets`. The helper,
raw data and manifests should be absent from Git status. Never force-add them.
The loader reuses identical manifests and refuses to replace differing bytes.

Each `data/splits/seed_<seed>.csv` has 16,800 records in source order,
header `sample_id,label,split`, zero-based labels and LF endings. For each seed,
the shared loader permutes rows within each training class using NumPy PCG64.
The official test set stays fixed. Do not create a second split procedure.

| Split | Per class | Originals per seed | Conditions | Feature rows per seed |
|---|---:|---:|---:|---:|
| train | 384 | 10,752 | Clean CNN training | — |
| validation | 48 | 1,344 | CNN checkpoint selection | — |
| calibration | 48 | 1,344 | 7 | 9,408 |
| test | 120 | 3,360 | 10 | 33,600 |

## 4. Use the verified representation

The original 13,440 training and 3,360 test images span 28 balanced classes.
All 16,800 grayscale rows match the MATLAB arrays after column-major
reconstruction. PNGs preserve only nonzero masks. All PNG filename labels
agreed with the CSVs. No invalid numerical cells or exact duplicate images
were found. The authors report separate official writer groups, but no usable
per-image writer IDs were available to verify or enforce writer-disjoint
subsets. Do not infer writers from row order.

Run this example in Python from the repository root after verification.

```python
from torch.utils.data import DataLoader
from src.dataset import AHCDDataset, CHARACTERS, load_ahcd_split

train = AHCDDataset("data", 42, "train")
item = train[0]
image = item["image"].numpy()  # float32 [1, 32, 32]
print(item["sample_id"], CHARACTERS[item["label"].item()], image.shape)
cal = load_ahcd_split("data", 42, "calibration")
batch = next(iter(DataLoader(cal, batch_size=128, shuffle=False)))
print(batch["image"].shape, batch["label"].shape, len(batch["sample_id"]))
```

Expect batch shapes `[128,1,32,32]`, `[128]` and 128 strings. The loader
already reconstructs each row in Fortran order, preserves bright strokes on
black and divides float32 pixels by 255 into [0,1]. Do not transpose, invert,
resize, threshold or normalize the shared input again. For OpenCV use a
private 2D copy such as `image[0].copy()` and keep the shared image intact.

The scalar label is int64. The loader subtracts one from source labels 1–28.
The following mapping follows the authors’ alphabet order and visual checks
of every class. No separate publisher Unicode codebook was found.

| Index | Letter | Index | Letter | Index | Letter | Index | Letter |
|---:|:---:|---:|:---:|---:|:---:|---:|:---:|
| 0 | ا | 7 | د | 14 | ض | 21 | ك |
| 1 | ب | 8 | ذ | 15 | ط | 22 | ل |
| 2 | ت | 9 | ر | 16 | ظ | 23 | م |
| 3 | ث | 10 | ز | 17 | ع | 24 | ن |
| 4 | ج | 11 | س | 18 | غ | 25 | ه |
| 5 | ح | 12 | ش | 19 | ف | 26 | و |
| 6 | خ | 13 | ص | 20 | ق | 27 | ي |

Use the original official partition plus five-digit zero-based CSV row,
for example `ahcd_train_00042` or `ahcd_test_03359`. Keep the loader’s ID
and label across seeds, subsets, shuffle order and all corruptions. An original
training image keeps its `train` prefix even when assigned to calibration.

## 5. Agree on one corruption implementation

The dataset APIs above are implemented. The following signatures for
`src/corruptions.py` are **proposals for Catherine to confirm** with Menna
and Maryam before final export.

- `apply_corruption(image, corruption, severity, experiment_seed, sample_id)`
- `get_corruption_conditions(split)`

Use one deterministic function for feature extraction and frozen CNN inference.
Agree on severity parameters, padding, clipping and seed derivation. For noise,
Issue #5 proposes a stable SHA-256 key from the seed, original ID, corruption
and severity, with a local NumPy generator. Avoid Python’s randomized hash
and global RNG state. Verify independence from row order, workers and batch size.
Compare representative contiguous float32 arrays or their SHA-256 fingerprints
across both pipelines for each seed and condition before export.

* Calibration and test use `clean` at 0, plus `gaussian_blur` and
  `gaussian_noise` at 1, 2 and 3 each.
* Only final test adds `low_contrast` at 1, 2 and 3. Exclude it from CNN
  augmentation, calibration fitting and every tuning run. Use separate
  development data for parameter selection. Keep variants in the original split.
* Retain the one blank Alif, `ahcd_train_06050`, assigned to train for every
  seed. Test blank, nonzero constant, dotless and fragmented images. Avoid
  division by zero and empty reductions. Constant-image contrast is zero.
  Return finite features for valid inputs and reject malformed or nonfinite inputs.
  Issue #6 proposes 0.5 for absent reference candidates. Confirm this fallback
  with Maryam. Never infer dots or corruption parameters from the label.

## 6. Verify feature delivery

Extract features from the shared corrupted pixels before CNN-specific
normalization. Save raw values to `data/features/seed_<seed>/<split>.npz`
for calibration and test using `numpy.savez_compressed`. Leave standardization
to Maryam’s calibrators. See the [shared interfaces](interfaces.md).

| Field | Type and shape |
|---|---|
| sample_ids, corruption | Unicode vectors [N] |
| severity | Integer [N] |
| quality_features | float32 [N,3] in blur, noise, contrast order |
| dot_features | float32 [N,1] for dot stability |
| labels, if included | int64 [N] matching the manifest |

Load with `allow_pickle=False`. Require exactly one row per original ID,
corruption and severity within each seed and split. Compare against the full
manifest × condition grid. Once logits exist, run
`src.alignment.load_aligned_data("data", seed, split)` for all six pairs.
It matches identifiers and reorders features. Pixel agreement needs the
separate checks above.

**Before starting feature work**, confirm the three hashes, example batch
shapes, blank handling plan and shared corruption API. Report version differences
and any failing key to Menna before producing final archives.

## Attribution

Ahmed El-Sawy, Mohamed Loey and Hazem EL-Bakry (2017).
[Arabic Handwritten Characters Recognition Using Convolutional Neural Network](https://www.wseas.org/multimedia/journals/computerresearch/2017/a045818-075.php).
*WSEAS Transactions on Computer Research*, 5, 11–19.
Kaggle lists [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)
for the database and [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/)
for its contents. Preserve attribution and notices. Review share-alike and
access obligations before distributing derived databases or public outputs.
