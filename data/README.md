# AHCD dataset and split reproduction

Nuqta-AI uses the Arabic Handwritten Characters Dataset (AHCD) for handwritten
character recognition and confidence calibration.

## Source and usage

Use [Mohamed Loey's Kaggle release, version 2](https://www.kaggle.com/datasets/mloey1/ahcd1/versions/2).
Cite Ahmed El-Sawy, Mohamed Loey and Hazem EL-Bakry (2017),
[Arabic Handwritten Characters Recognition Using Convolutional Neural Network](https://www.wseas.org/multimedia/journals/computerresearch/2017/a045818-075.php),
*WSEAS Transactions on Computer Research*, 5, 11–19.

Kaggle lists the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/)
and [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/).
Credit the source and license, preserve notices and review share-alike and access
obligations before public redistribution of derived databases. Keep the original
dataset, generated manifests and large generated files out of Git. Share the
source link and hashes with collaborators.

## Acquire the reference files

Run the following from the repository root in the project Python environment.
Save this block as a local script outside Git or run it in a Python session.
It reuses a matching ZIP and never replaces an existing file. If Kaggle requires
sign-in, download version 2 through the linked page and place the original ZIP
at `data/raw/ahcd/source/ahcd_v2.zip`. The SHA-256 below was measured locally
during Phase 2. Investigate any mismatch before proceeding.

```python
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import hashlib

root = Path("data/raw/ahcd")
archive = root / "source/ahcd_v2.zip"
archive.parent.mkdir(parents=True, exist_ok=True)
url = "https://www.kaggle.com/api/v1/datasets/download/mloey1/ahcd1?datasetVersionNumber=2"
sha = "d658730d82932ed04db10f086ffffde635ac3c0decf3ee238251c4577d59640c"
if archive.exists():
    payload = archive.read_bytes()
else:
    with urlopen(url, timeout=120) as response:
        payload = response.read()
if hashlib.sha256(payload).hexdigest() != sha:
    raise ValueError("Unexpected AHCD archive")
if not archive.exists():
    with archive.open("xb") as stream:
        stream.write(payload)

with ZipFile(archive) as source:
    if source.testzip() is not None:
        raise ValueError("Bad ZIP CRC")
    for name in source.namelist():
        lowercase = "/" in name and name[0].islower()
        base = root / "original" / ("lowercase_paths" if lowercase else "primary")
        path = base / name
        if path.exists():
            if path.read_bytes() != source.read(name):
                raise ValueError(f"Conflicting original file {path}")
        else:
            source.extract(name, base)
```

The verified archive contains 33,613 files. Windows can merge directories that
differ only in case. The two extraction roots preserve those paths separately.
All 16,804 lowercase copies match the primary entries byte for byte. Four extra
root CSVs are also copies. Read only these headerless files under
`data/raw/ahcd/original/primary/Arabic Handwritten Characters Dataset CSV/`.

| File | Rows | Columns |
|---|---:|---:|
| `csvTrainImages 13440x1024.csv` | 13,440 | 1,024 |
| `csvTrainLabel 13440x1.csv` | 13,440 | 1 |
| `csvTestImages 3360x1024.csv` | 3,360 | 1,024 |
| `csvTestLabel 3360x1.csv` | 3,360 | 1 |

## Shared representation

Each grayscale row reconstructed as `row.reshape(32, 32, order="F")` matches
the MATLAB image exactly. Preserve bright ink on black, convert to float32 and
divide by 255. PNGs contain only the binary nonzero masks. Do not mix these
representations, invert, rotate, resize, binarize or apply dataset-wide normalization.

The source label is the model index plus one. The order below was checked
against the authors' Alef-to-Yeh description and visual examples of all classes.
Every PNG filename agrees with its CSV label. No separate Unicode codebook
was supplied.

| Model indices | Characters in ascending index order |
|---|---|
| 0–6 | `0=ا 1=ب 2=ت 3=ث 4=ج 5=ح 6=خ` |
| 7–13 | `7=د 8=ذ 9=ر 10=ز 11=س 12=ش 13=ص` |
| 14–20 | `14=ض 15=ط 16=ظ 17=ع 18=غ 19=ف 20=ق` |
| 21–27 | `21=ك 22=ل 23=م 24=ن 25=ه 26=و 27=ي` |

IDs use the official partition and five-digit zero-based original row before
any shuffle, e.g. `ahcd_train_00000` and `ahcd_test_03359`. Never change them
for subsets, seeds or corruptions. The PNG ID is the CSV row plus one.

One training image, `ahcd_train_06050`, is entirely black and labeled Alif.
Keep it unchanged and handle zero foreground safely. It fell in train for all
three seeds without special placement. No exact duplicate rasters or conflicting
duplicate labels were found. Near duplicates remain possible. The authors report
60 participants and disjoint official writer groups. No usable per-image writer
IDs were found, so writer separation cannot be independently checked or guaranteed
for the three training-derived subsets.

## Generate and verify splits

Run from the repository root after extraction using the locked environment
(NumPy 2.4.6). The command reads the data directory and seeds from
`configs/default.yaml`.

```shell
python -c "from pathlib import Path; from src.pipeline import load_config; from src.dataset import create_dataset_splits; c=load_config(); d=Path(c['paths']['data']); print([create_dataset_splits(d,s,d/'splits') for s in c['seeds']])"
python -c "from pathlib import Path; import hashlib; [print(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(Path('data/splits').glob('seed_*.csv'))]"
```

For each seed, one local NumPy PCG64 generator permutes the official training
row indices for each class in ascending label order. In each permutation the
first 384 enter train, the next 48 validation and the last 48 calibration.
Official test membership is fixed. All 16,800 originals occur once per seed.

| Split | Per class | Total | Purpose |
|---|---:|---:|---|
| train | 384 | 10,752 | Clean CNN training (80%) |
| validation | 48 | 1,344 | CNN checkpoint selection (10%) |
| calibration | 48 | 1,344 | Fit calibration after freezing the CNN (10%) |
| test | 120 | 3,360 | Final clean and corrupted evaluation |

Use separate development data for calibration tuning. Never use test data for
fitting or tuning. Reserve low contrast for final evaluation. Assign originals
before corruption and keep all variants in the same split.

Each `data/splits/seed_<seed>.csv` contains the header `sample_id,label,split`
and 16,800 rows with zero-based labels, official training rows first and official
test rows second, each in source order. Files are UTF-8 with LF line endings.
Creation reuses identical bytes and refuses conflicts. Loading checks the full
saved manifest against the source labels, IDs and deterministic assignment for
the specified seed. Reordering or changing line endings will fail this check.

| Seed | SHA-256 |
|---|---|
| 42 | `44a1f47edac248b6b9a5e50e96722e9c9a1735a9d1dbb69bc0434bc33f7dfc71` |
| 123 | `17af06b330fd8b3ff67a6b0743739b51a5492da7b68b83051712df96643e894b` |
| 2026 | `82a565eb6e1be488937fd6e4b59f95be18c273ff3e9ce7de13cbccd79aa83c61` |

## Loader API for Menna and Catherine

- `create_dataset_splits(data_dir, seed, output_dir) -> Path` writes one manifest.
- `AHCDDataset(data_dir, seed, split)` reads from the configured data root.
- `load_ahcd_split(data_dir, seed, split) -> AHCDDataset` uses the same constructor.

Pass the data root containing both `raw/` and `splits/`. For a custom root,
generate into its `splits/` subdirectory. Each item has a float32 image
`[1, 32, 32]` in [0, 1], a scalar int64 label in 0–27 and a string ID.

```python
from torch.utils.data import DataLoader
from src.dataset import load_ahcd_split

ds = load_ahcd_split("data", 42, "calibration")
batch = next(iter(DataLoader(ds, batch_size=128, shuffle=False)))
images = batch["image"]        # [128, 1, 32, 32]
labels = batch["label"]        # [128]
sample_ids = batch["sample_id"]
```

Use Catherine's shared corruption implementation later with the same seed,
sample ID, corruption and severity. Extract raw features from the exact same
corrupted pixels before CNN-specific normalization. Compare representative
arrays or byte hashes across pipelines. Keep the original ID for alignment.
