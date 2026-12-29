"""Frozen design shared by offline replay, paid run and outcome checks."""
import hashlib
import json
import random
from itertools import product
from pathlib import Path

from protocol import SPACE

SOURCE_SEEDS = list(range(3101, 3105))
TARGET_SEEDS = list(range(4101, 4113))
CENTER = "111"
GRID = ["".join(s) for s in product("012", repeat=3)]
SOURCE_CODES = [CENTER] + [s for s in GRID if s.count("1") == 2]
GROUPS = ["cold", "same", "cross", "v3"]
N_VAL = 2000
EPOCHS = 8


def configuration(code):
    if code not in GRID:
        raise ValueError("Invalid three-level configuration")
    return {name: levels[int(i)] for i, (name, levels) in zip(code, SPACE.items())}


def move(parent, child):
    # Match exact transitions. A 0->2 change is not evidence about 1->2.
    a, b = configuration(parent), configuration(child)
    keys = [name for name in SPACE if a[name] != b[name]]
    if len(keys) != 1:
        raise ValueError("Expected one changed coordinate")
    key = keys[0]
    return f"{key}:{a[key]:g}→{b[key]:g}"


def partition(labels, old):
    """Never release previously used images to the new final holdout."""
    sizes = {"source_train":1600, "source_val":400, "target_train":2400, "target_val":600}
    pools = {k: [] for k in ["holdout", *sizes]}
    rng = random.Random(20261229)
    for cls in range(10):
        ids = [i for i, v in enumerate(labels) if v == cls]
        fresh = [i for i in ids if i not in old]
        if len(ids) != 6000 or len(fresh) < 1000:
            raise ValueError("Need 6,000/class and at least 1,000 unused examples/class")
        final = rng.sample(fresh, 1000)
        pools["holdout"].extend(final)
        excluded = set(final)
        remaining = [i for i in ids if i not in excluded]
        rng.shuffle(remaining)
        start = 0
        for name, width in sizes.items():
            pools[name].extend(remaining[start:start+width])
            start += width
    return pools


def draw(pools, seed):
    if seed not in SOURCE_SEEDS + TARGET_SEEDS:
        raise ValueError("Unknown trial seed")
    prefix = "source" if seed in SOURCE_SEEDS else "target"
    rng = random.Random(seed)

    def sample(field, n):
        ids = pools[prefix+"_"+field]
        width = len(ids)//10
        return [i for j in range(10)
                for i in rng.sample(ids[j*width:(j+1)*width], n)]
    return sample("train", 1000), sample("val", N_VAL//10)


def packed(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def fingerprint(x):
    return hashlib.sha256(packed(x).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, x):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes((json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode())
    tmp.replace(path)


def filehash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
