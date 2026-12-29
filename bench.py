"""Real training only. No official test split is loaded in this study."""
from pathlib import Path
from time import perf_counter
import torch
from data import load_fashion
from training import split_indices, fit, _network, evaluate
from design import (SOURCE_SEEDS, TARGET_SEEDS, SOURCE_CODES, GRID, EPOCHS, N_VAL,
                    read, save, configuration, filehash, partition, draw, fingerprint)


def dataset(path, download=False):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = load_fashion(path,download=download,test=False)
    old = set()
    for seed in (42,123,2026):
        sets = split_indices(data[1],seed,10000,2000,0)
        old.update(i for group in sets.values() for i in group)
    if fingerprint(sorted(old)) != "d9ed3bc9b7382d3578ccc9ee0f58ed4976fa1700977b38b9faf50afe9b67f23a":
        raise ValueError("Different dataset or old splits")
    pools = partition(data[1].tolist(),old)
    if (set(pools["holdout"]) & old or len(set().union(*pools.values())) != 60000
            or fingerprint(pools["holdout"]) != "ceab31e864115d1419634069e218d930406b2250cb0736557a3d9c9ec67222d4"):
        raise ValueError("Invalid split")
    return data,pools


def samples(data,pools,seed):
    return tuple(tuple(x[ix] for x in data) for ix in draw(pools,seed))


def fresh(seed,model,code,pair):
    if (seed not in SOURCE_SEEDS+TARGET_SEEDS or model not in ("cnn","mlp") or
        (seed in SOURCE_SEEDS and code not in SOURCE_CODES) or
        (seed in TARGET_SEEDS and model!="cnn")):
        raise ValueError("Unknown fit")
    curve, net = fit(model,configuration(code),seed,*pair,EPOCHS)
    return curve,net


class Fits:
    """Cache a deterministic fit once. Branches receive exactly one requested curve."""
    def __init__(self,root,data,pools):
        self.root = root
        self.data, self.pools = data,pools
        self.seed = None

    def __call__(self,seed,model,code):
        path = self.root/"cache"/str(seed)/model/(code+".json")
        if path.exists():
            return read(path)["curve"]
        if self.seed != seed:
            self.pair = samples(self.data,self.pools,seed)
            self.seed = seed
        tick = perf_counter()
        curve,net = fresh(seed,model,code,self.pair)
        record = dict(curve=curve,seconds=round(perf_counter()-tick,4))
        if seed in TARGET_SEEDS:
            weight = self.root/"weights"/str(seed)/(code+".pt")
            weight.parent.mkdir(parents=True,exist_ok=True)
            torch.save(net.state_dict(),weight)
            record["sha256"] = filehash(weight)
        save(path,record)
        print(f"fit {seed} {model} {code} [{record['seconds']}s]",flush=True)
        return curve

    def all_records(self):
        return {f"{seed}/{model}/{code}": read(self.root/"cache"/str(seed)/model/(code+".json"))
                for seed in SOURCE_SEEDS+TARGET_SEEDS
                for model in (["cnn","mlp"] if seed in SOURCE_SEEDS else ["cnn"])
                for code in (SOURCE_CODES if seed in SOURCE_SEEDS else GRID)}


def complete_grid(root, data_path, seeds):
    if not all((root/f"{stage}.json").exists() for stage in ("selected","probes")):
        raise RuntimeError("Lock decisions and probes before completing the table")
    work = Fits(root,*dataset(data_path))
    for seed in seeds:
        for c in GRID:
            work(seed,"cnn",c)


def evaluate_locked(root, data, pools):
    from runner import check_lock
    locked = check_lock(root)
    final = tuple(x[pools["holdout"]] for x in data)
    results = {}
    for s,weights in locked.items():
        results[s] = {}
        for code in weights:
            model = _network("cnn",configuration(code)["dropout"])
            model.load_state_dict(torch.load(root/"weights"/s/(code+".pt"),
                                             map_location="cpu",weights_only=True))
            stats = evaluate(model,final)
            results[s][code] = dict(correct=round(stats["acc"]*len(final[1])),**stats)
    return results
