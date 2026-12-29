"""Load Fashion-MNIST IDX files. Only --download permits dataset requests."""

import gzip
import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
# Published Fashion-MNIST archive checksums, also used in torchvision.datasets.FashionMNIST.
FILES = {
    "train": ("8d4fb7e6c68d591d4c3dfef9ec88bf0d", "25c81989df183df01b3e8a0aad5dffbe"),
    "t10k": ("bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310"),
}


def _read(root, name, checksum, offset, download):
    path = root / name
    cached = path.is_file()
    if cached:
        archive = path.read_bytes()
    elif download:
        with urlopen(BASE_URL + name, timeout=90) as response:
            archive = response.read()
    else:
        raise FileNotFoundError(f"{path} missing. Use --download to fetch Fashion-MNIST.")
    if hashlib.md5(archive).hexdigest() != checksum:
        raise ValueError(f"Invalid checksum for {path}. Check the file or use a clean cache.")
    if not cached:
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)
    return torch.frombuffer(bytearray(gzip.decompress(archive)), dtype=torch.uint8, offset=offset)


def load_fashion(root: Path, *, download=False, test=False):
    prefix, size = ("t10k", 10000) if test else ("train", 60000)
    image_hash, label_hash = FILES[prefix]
    images = _read(root, prefix + "-images-idx3-ubyte.gz", image_hash, 16, download)
    labels = _read(root, prefix + "-labels-idx1-ubyte.gz", label_hash, 8, download)
    return images.reshape(size, 28, 28), labels.reshape(size).long()
