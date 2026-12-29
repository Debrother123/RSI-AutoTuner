"""Reconstruct all distinct earlier index files. Load only Fashion-MNIST training labels."""
import argparse
from collections import Counter
import gzip
from hashlib import md5
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
from design import SOURCE_SEEDS, TARGET_SEEDS, read, draw, partition, fingerprint


def pair_counts(samples):
    distinct=[set(v) for v in samples]
    pairs=[len(a&b) for a,b in combinations(distinct,2)]
    return dict(pairs=len(pairs),minimum=min(pairs),maximum=max(pairs),mean=mean(pairs))


def check(data,run):
    import torch
    from training import split_indices
    from data import FILES
    archive=(data/"train-labels-idx1-ubyte.gz").read_bytes()
    if md5(archive).hexdigest()!=FILES["train"][1]:
        raise ValueError("Unexpected labels")
    labels=torch.tensor(list(gzip.decompress(archive)[8:]))
    old=set()
    files=read(BASE/"evidence"/"index_log.json")
    for row in files:
        parts=split_indices(labels,*row["arguments"])
        if fingerprint(parts)!=row["index_sha256"]:
            raise ValueError("An earlier index could not be reconstructed")
        old.update(i for values in parts.values() for i in values)
    pools=partition(labels.tolist(),old)
    prior=read(run/"settings.json")
    sets=[set(ids) for ids in pools.values()]
    if set.union(*sets)!=set(range(60000)) or any(a&b for a,b in combinations(sets,2)):
        raise ValueError("Missing or shared sample across pools")
    if old.intersection(pools["holdout"]) or any(
            fingerprint(pool)!=prior["pools"][name] for name,pool in pools.items()):
        raise ValueError("Invalid role assignment")
    classes=Counter(labels[pools["holdout"]].tolist())
    if classes!={i:1000 for i in range(10)}:
        raise ValueError("Wrong holdout distribution")
    sample={n:draw(pools,n) for n in SOURCE_SEEDS+TARGET_SEEDS}
    if {str(n):fingerprint(v) for n,v in sample.items()}!=prior["samples"]:
        raise ValueError("Different within-pool draw")
    report=dict(index_files=sum(row["occurrences"] for row in files),unique_splits=len(files),
                previous_count=len(old),previous_index_sha256=fingerprint(sorted(old)),
                holdout_overlap=len(old.intersection(pools["holdout"])),holdout_per_class=1000,
                pool_sizes={name:len(pool) for name,pool in pools.items()})
    for group,seeds in (("source",SOURCE_SEEDS),("target",TARGET_SEEDS)):
        used={i for n in seeds for ids in sample[n] for i in ids}
        report[group]=dict(unique_samples=len(used),old_overlap=len(used&old),
               train=pair_counts(sample[n][0] for n in seeds),
               validation=pair_counts(sample[n][1] for n in seeds))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--run",type=Path,default=Path("run"))
    args=p.parse_args()
    result=check(args.data,args.run)
    print(json.dumps(result,indent=2))
    if result!=read(BASE/"evidence"/"splits.json"):
        raise ValueError("Changed overlap statistics")
