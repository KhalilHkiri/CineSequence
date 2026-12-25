"""Download MovieLens and verify it. Run: uv run python -m personal_netflix.data.download [name]"""

import argparse
import hashlib
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi

BASE_URL = "https://files.grouplens.org/datasets/movielens"
DATA_DIR = Path(__file__).resolve().parents[3] / "data"
SMALL, LARGE = "ml-latest-small", "ml-32m"
# Pinned so that a changed or corrupted download fails loudly instead of altering results.
SHA256 = {
    SMALL: "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436",
    LARGE: "e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee",
}


def download(dataset: str = SMALL, data_dir: Path = DATA_DIR) -> Path:
    """Return the dataset folder, downloading it on the first call."""
    target = data_dir / dataset
    if (target / "ratings.csv").exists():
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / f"{dataset}.zip"
    # Windows may lack GroupLens's root certificate, so verify against Mozilla's list instead.
    context = ssl.create_default_context(cafile=certifi.where())
    url = f"{BASE_URL}/{dataset}.zip"
    with (
        urllib.request.urlopen(url, timeout=60, context=context) as response,
        archive.open("wb") as file,
    ):
        shutil.copyfileobj(response, file)

    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != SHA256[dataset]:
        archive.unlink()
        raise RuntimeError(f"Checksum mismatch for {dataset}: got {digest}")

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_dir)
    archive.unlink()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", choices=list(SHA256), default=SMALL)
    print(f"Dataset ready in {download(parser.parse_args().dataset)}")
