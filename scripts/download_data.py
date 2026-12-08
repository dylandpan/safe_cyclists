"""Download the public training datasets from Hugging Face into data/.

  python scripts/download_data.py bdd      # BDD100K labelled 10K val set, FiftyOne export (~0.7 GB)
  python scripts/download_data.py plates   # Roboflow licence-plate set mirror (~0.2 GB zipped)
  python scripts/download_data.py all

KITTI needs an account, so it is downloaded by hand (see scripts/prepare_kitti.py).
The Varia test clips are already in data/varia/.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
BDD_REPO = "dgural/bdd100k"
PLATES_REPO = "keremberke/license-plate-object-detection"


def bdd(data: Path):
    """BDD100K val images + labels as one FiftyOne samples.json -> data/bdd100k_val_fo/."""
    snapshot_download(BDD_REPO, repo_type="dataset", local_dir=data / "bdd100k_val_fo",
                      allow_patterns=["data/*", "samples.json"])


def plates(data: Path):
    """Plate zips -> data/plates_hf/data/, unzipped to data/plates_hf/raw/{train,valid,test}/."""
    dst = data / "plates_hf"
    snapshot_download(PLATES_REPO, repo_type="dataset", local_dir=dst,
                      allow_patterns=["data/train.zip", "data/valid.zip", "data/test.zip", "*.md", "*.txt"])
    for split in ("train", "valid", "test"):
        with zipfile.ZipFile(dst / "data" / f"{split}.zip") as z:
            z.extractall(dst / "raw" / split)


def main():
    """Parse the dataset name and download it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["bdd", "plates", "all"])
    ap.add_argument("--data", default=str(ROOT / "data"))
    a = ap.parse_args()
    data = Path(a.data)
    if a.what in ("bdd", "all"):
        bdd(data)
    if a.what in ("plates", "all"):
        plates(data)
    print("done ->", data)


if __name__ == "__main__":
    main()
