"""Run the fixed V4 study once, or reproduce it without an API key."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import platform
import shutil
from pathlib import Path

from design import (SOURCE_SEEDS, TARGET_SEEDS, GRID, CENTER, draw, fingerprint, filehash,
                    packed, read, save)
from loop import snapshots, search_one, metrics, probes, controls, correct
from study_client import StudyClient, LEDGER

# A stopped first attempt, before any target action. Preserve all its costs.
FIRST_LEDGER = "56162403ea8b7eb20ac730ecfbbe2ace3cd019a7aff5674c4d7cd62e7b9a574a"
FIRST_HEADER = "a164c3b5c16c8d58601a8e701cbd09b8badc7b90c15fa690dba41a1797e31f7d"


class Budget(StudyClient):
    limit = 660

    def __init__(self,key,root,previous=None):
        super().__init__(key,root,previous)
        self.discarded = 0
        if fingerprint(self.ledger[:28])==FIRST_LEDGER:
            # All four rejected responses are retained for accounting only.
            self.prefix=type(self.prefix)(e for e in self.prefix if not 11<=e["call"]<=14)
            self.discarded = 4

    def start_ledger(self):
        # Make any resumable output carry its paid prefix before writing settings.
        with (self.root/LEDGER).open("x",encoding="utf8") as f:
            for event in self.ledger:
                print(packed(event),file=f)
        self._started=True

    def stats(self):
        return dict(super().stats(),discarded_before_restart=self.discarded)

    def for_group(self, group):
        def reply(prompt, payload):
            self.options = dict(StudyClient.options,max_tokens=1000 if group.endswith("/v3") else 384)
            return self.ask(self.root/group,prompt,payload)
        return reply


FILES = ("PROTOCOL.md","design.py","learner.py","controls.py","loop.py","runner.py",
         "bench.py","policy.py","agent.py","feedback.py","protocol.py","training.py",
         "deepseek.py","study_client.py","data.py","requirements.txt","AMENDMENT.md")
LOCKED = ("banks","selected","probes","table","controls")


def hashes():
    return {name:filehash(Path(__file__).with_name(name)) for name in FILES}


def validate_resume(previous,frozen):
    header = read(previous/"settings.json")
    old=header["frozen"]
    if filehash(previous/"settings.json")==FIRST_HEADER:
        from study_client import read_ledger
        if (fingerprint(read_ledger(previous))!=FIRST_LEDGER or (previous/"plans.jsonl").exists()
                or (previous/"selected.json").exists()):
            raise ValueError("Not the documented pre-decision interruption")
        old=dict(old,**{k:frozen[k] for k in ("runner.py","learner.py","AMENDMENT.md")})
    if (old != frozen or header["mode"]!="live" or not (previous/LEDGER).is_file() or
            (previous/"evaluation.json").exists()):
        raise ValueError("Only an unfinished identical study may resume")
    if (previous/"lock.json").exists():
        check_lock(previous)


def restore(previous,root):
    """Reuse only complete atomic cache records on an interrupted live run."""
    header=read(previous/"settings.json")
    if filehash(previous/"settings.json")==FIRST_HEADER:
        header["frozen"]=hashes()
    if header != read(root/"settings.json"):
        raise ValueError("Changed runtime or sample split")
    for path in (previous/"cache").glob("*/*/*.json"):
        record = read(path)
        seed,model,name = path.relative_to(previous/"cache").parts
        if len(record["curve"])!=8:
            raise ValueError("Partial fit")
        if int(seed) in TARGET_SEEDS:
            weight=previous/"weights"/seed/(path.stem+".pt")
            if not weight.is_file() or filehash(weight)!=record["sha256"]:
                continue
            (root/"weights"/seed).mkdir(exist_ok=True,parents=True)
            shutil.copyfile(weight,root/"weights"/seed/weight.name)
        save(root/"cache"/seed/model/name,record)


def freeze(root,weights):
    save(root/"lock.json",dict(files={k:filehash(root/(k+".json")) for k in LOCKED},
                                weights=weights))


def check_lock(root):
    lock = read(root/"lock.json")
    if lock["files"] != {k:filehash(root/(k+".json")) for k in LOCKED}:
        raise ValueError("Frozen artifacts changed")
    for s, codes in lock["weights"].items():
        for code, digest in codes.items():
            if filehash(root/"weights"/s/(code+".pt"))!=digest:
                raise ValueError("Weight mismatch")
    return lock["weights"]


def append(root, name, **data):
    with (root/(name+".jsonl")).open("a",encoding="utf8") as f:
        print(packed(dict(utc=datetime.now(timezone.utc).isoformat(),**data)),file=f,flush=True)


def run(root,data_path,download,live,previous,jobs):
    import torch
    from bench import dataset, Fits, complete_grid, evaluate_locked
    frozen = hashes()
    if previous:
        if live:
            validate_resume(previous,frozen)
        elif read(previous/"settings.json")["frozen"] != frozen or not (previous/"evaluation.json").exists():
            raise ValueError("Need a complete, matching study to replay")
    data,pools = dataset(data_path,download)
    key = None
    if live and not (previous and (previous/"probes.json").exists()):
        from deepseek import read_key
        key = read_key()
    root.mkdir(parents=True,exist_ok=False)
    api = Budget(key,root,previous if previous and (previous/LEDGER).exists() else None)
    if not live and not api.prefix:
        raise ValueError("No saved model replies")
    api.start_ledger()
    save(root/"settings.json",dict(mode="live" if live else "replay",frozen=frozen,
         source=SOURCE_SEEDS,target=TARGET_SEEDS,threads=4,torch=str(torch.__version__),
         python=platform.python_version(),model=StudyClient.options,non_v3_max_tokens=384,
         limit=api.limit,pools={k:fingerprint(v) for k,v in pools.items()},
         samples={s:fingerprint(draw(pools,s)) for s in SOURCE_SEEDS+TARGET_SEEDS}))

    def event(stage,**info):
        print(stage,info,api.stats()["cost"],flush=True)
        append(root,"events",stage=stage,http_attempts=api.calls,**info)
    event("frozen",settings=filehash(root/"settings.json"),discarded=api.discarded)
    if live and previous:
        restore(previous,root)
    fits = Fits(root,data,pools)
    banks = snapshots(api.for_group,fits)
    save(root/"banks.json",banks)
    event("sources_done",digest=filehash(root/"banks.json"))
    chosen,bases = {},{}
    for seed in TARGET_SEEDS:
        def record(plan):
            append(root,"plans",**plan)
        runs = search_one(seed,banks,api.for_group,lambda c:fits(seed,"cnn",c),record)
        save(root/"runs"/f"{seed}.json",runs)
        chosen[str(seed)] = {k:metrics(rows) for k,rows in runs.items()}
        bases[seed] = runs["cold"][0]
        event("seed_done",seed=seed,digest=filehash(root/"runs"/f"{seed}.json"))
    save(root/"selected.json",chosen)
    event("agents_locked",digest=filehash(root/"selected.json"))
    comparisons = {s:probes(s,banks,bases[s],api.for_group) for s in TARGET_SEEDS}
    if api.prefix:
        raise RuntimeError("Not all historical requests were consumed")
    save(root/"probes.json",comparisons)
    save(root/"cost.json",api.stats())
    event("probes_done",digest=filehash(root/"probes.json"))
    # No more LLM requests. Now measure all previously unqueried target points.
    if jobs == 1:
        complete_grid(root,data_path,TARGET_SEEDS)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            tasks=[pool.submit(complete_grid,root,data_path,TARGET_SEEDS[j::jobs]) for j in range(jobs)]
            for task in tasks:
                task.result()
    records = fits.all_records()
    save(root/"table.json",records)
    event("table_done",count=len(records))
    reference,weights = {},{}
    for s,items in chosen.items():
        table = {c:correct(records[f"{s}/cnn/{c}"]["curve"]) for c in GRID}
        reference[s] = controls(table,banks)
        needed = {m["winner"] for m in items.values()} | {CENTER}
        for v in reference[s].values():
            needed.update(v["winners"])
        weights[s] = {c:records[f"{s}/cnn/{c}"]["sha256"] for c in sorted(needed)}
    save(root/"controls.json",reference)
    if hashes()!=frozen:
        raise RuntimeError("Frozen files changed")
    freeze(root,weights)
    if live and previous and (previous/"lock.json").exists():
        if read(previous/"lock.json") != read(root/"lock.json"):
            raise RuntimeError("Refusing to change an existing lock")
    event("all_locked",digest=filehash(root/"lock.json"))
    result = evaluate_locked(root,data,pools)
    save(root/"evaluation.json",result)
    event("final_done",digest=filehash(root/"evaluation.json"))
    if not live:
        for name in ("banks","selected","probes","controls","evaluation"):
            if read(root/(name+".json"))!=read(previous/(name+".json")):
                raise RuntimeError("Different result: "+name)
        old = read(previous/"table.json")
        if any({k:v for k,v in row.items() if k!="seconds"} !=
               {k:v for k,v in old[key].items() if k!="seconds"} for key,row in records.items()):
            raise RuntimeError("Recomputed curve or weight differs")
        print("Offline replay matched every fit and selection.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live",action="store_true",help="Paid DeepSeek requests")
    mode.add_argument("--replay",type=Path,help="Offline, retrain using saved answers")
    parser.add_argument("--resume-from",type=Path,help="With --live only; replay the entire previous ledger first")
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--jobs",type=int,choices=(1,2,3),default=2,help="Post-lock grid workers")
    args=parser.parse_args()
    if args.out.exists() or (args.resume_from and not args.live):
        parser.error("Need new --out. --resume-from requires --live.")
    run(args.out,args.data,args.download,args.live,args.replay or args.resume_from,args.jobs)
