"""Download MovieLens and verify it. Run: uv run python -m personal_netflix.data.download"""

import hashlib
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi

DATASET = "ml-latest-small"
BASE_URL = "https://files.grouplens.org/datasets/movielens"
DATA_DIR = Path(__file__).resolve().parents[3] / "data"
# Pinned so that a changed or corrupted download fails loudly instead of altering results.
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"


def download(data_dir: Path = DATA_DIR) -> Path:
    """Return the dataset folder, downloading it on the first call."""
    target = data_dir / DATASET
    if (target / "ratings.csv").exists():
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{DATASET}.zip"
    # Windows may lack GroupLens's root certificate, so verify against Mozilla's list instead.
    context = ssl.create_default_context(cafile=certifi.where())
    url = f"{BASE_URL}/{DATASET}.zip"
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        archive.write_bytes(response.read())

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        archive.unlink()
        raise RuntimeError(f"Checksum mismatch for {DATASET}: got {digest}")

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    archive.unlink()
    return target


if __name__ == "__main__":
    print(f"Dataset ready in {download()}")
