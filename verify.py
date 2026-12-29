"""Offline audit with standard Python. Optionally recompute the locked holdout."""
import argparse
from collections import Counter
from datetime import datetime
import json
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from design import (CENTER, GRID, SOURCE_CODES, SOURCE_SEEDS, TARGET_SEEDS, N_VAL,
                    filehash, read, fingerprint, packed)
from loop import snapshots, search_one, metrics, controls, correct, probes
from runner import Budget, check_lock, hashes, FIRST_LEDGER, FIRST_HEADER
from study_client import read_ledger, money, STOP_MICRO


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def unique_keys(items):
    require(len(dict(items))==len(items), "Ambiguous duplicate fields in raw reply")
    return dict(items)


class OrderedReplay(Budget):
    """In addition to structural equality, check the order seen by the language model."""
    last = None

    def ask(self, folder, prompt, payload):
        if not self.prefix:
            raise RuntimeError("Incomplete offline trace")
        entry=self.prefix[0]
        require(packed(entry["request"])==packed(json.loads(payload)),
                f"Changed request order at {entry['call']}")
        options=dict(Budget.options,max_tokens=1000 if entry["group"].endswith("/v3") else 384)
        messages=[dict(role="system",content=prompt),dict(role="user",content=payload)]
        body=json.dumps(dict(options,messages=messages),ensure_ascii=False).encode()
        require(len(body)==self.sizes[entry["call"]],"Original request byte count differs")
        if entry.get("answer"):
            try:
                json.loads(entry["answer"],object_pairs_hook=unique_keys)
            except json.JSONDecodeError:
                pass  # A rejected answer must take the same retry path.
        self.last=entry
        return super().ask(folder,prompt,payload)

    def __init__(self, *args):
        super().__init__(*args)
        self.sizes={x["call"]:x["body_bytes"] for x in self.ledger if x["event"]=="reserve"}


def accounting(entries):
    """Independently check the cost ceiling before every recorded HTTP attempt."""
    reserves, responses, tokens = {}, {}, Counter()
    total = 0
    for item in entries:
        n = item["call"]
        if item["event"] == "reserve":
            require(n == len(reserves)+1 and n <= Budget.limit,"Invalid call sequence")
            maximum = 1000 if item["group"].endswith("/v3") else 384
            cap = (item["body_bytes"]+1024)*2+maximum*8
            require(item["reserve_micro"] == cap, "Unexpected precharge")
            total += cap
            require(total <= STOP_MICRO, "Reserve ceiling exceeded")
            reserves[n]=item
        else:
            require(item["event"]=="result" and n in reserves and n not in responses
                    and n==len(reserves), "Missing or duplicated response")
            require(all(item[k]==reserves[n][k] for k in ("group","utc")), "Group/time mismatch")
            maximum = 1000 if item["group"].endswith("/v3") else 384
            responses[n]=item
            if "usage" in item:
                u=item["usage"]
                require(item["http_status"]==200 and item["model"]=="deepseek-flash",
                        "Unexpected provider")
                require(u["total_tokens"]==u["prompt_tokens"]+u["completion_tokens"]
                        and 0<=u["prompt_cache_hit_tokens"]<=u["prompt_tokens"]
                        and u["prompt_tokens"]<=reserves[n]["body_bytes"]+1024
                        and 0<=u["completion_tokens"]<=maximum, "Invalid token counts")
                tokens.update(u)
    return dict(cost=money(entries),tokens=dict(tokens),attempts=len(reserves),
                reported=sum("usage" in x for x in responses.values()))


def check_events(root):
    events=lines(root/"events.jsonl")
    order=["frozen","sources_done"]+["seed_done"]*12+[
        "agents_locked","probes_done","table_done","all_locked","final_done"]
    require([e["stage"] for e in events]==order, "Unexpected stage order")
    require([e["seed"] for e in events if e["stage"]=="seed_done"]==TARGET_SEEDS,
            "Missing or swapped seed")
    files={"sources_done":"banks","agents_locked":"selected","probes_done":"probes",
           "all_locked":"lock","final_done":"evaluation"}
    require(events[0]["settings"]==filehash(root/"settings.json"), "Settings digest")
    for e in events:
        if e["stage"]=="seed_done":
            require(e["digest"]==filehash(root/"runs"/f"{e['seed']}.json"), "Trial file changed")
        if e["stage"] in files:
            require(e["digest"]==filehash(root/(files[e["stage"]]+".json")), "Checkpoint digest")
    times=[datetime.fromisoformat(e["utc"]) for e in events]
    require(times==sorted(times),"Invalid event chronology")
    require(len(set(e["http_attempts"] for e in events[-4:]))==1,
            "API activity after agent and probe lock")
    require(events[-3]["count"]==380, "Wrong number of training keys")
    return events


def phase_audit(events,ledger):
    """Compare the live log to event boundaries, allowing an accounted resume prefix."""
    skip=events[0]["http_attempts"]
    by_name={e["stage"]:e for e in events}
    ends={e["seed"]:e for e in events if e["stage"]=="seed_done"}
    previous=None
    for item in ledger:
        if item["call"]<=skip:
            continue
        parts=item["group"].split("/")
        if parts[0]=="source":
            begin,end=events[0],by_name["sources_done"]
        elif parts[0]=="target":
            s=int(parts[1])
            begin,end=ends.get(s-1,by_name["sources_done"]),ends[s]
        elif parts[0]=="probe":
            begin,end=by_name["agents_locked"],by_name["probes_done"]
        else:
            raise ValueError("Unknown phase")
        start=datetime.fromisoformat(item["utc"])
        finish=datetime.fromisoformat(item.get("ended_utc",item["utc"]))
        require(datetime.fromisoformat(begin["utc"])<=start<=finish<=datetime.fromisoformat(end["utc"])
                and begin["http_attempts"]<item["call"]<=end["http_attempts"],
                "Call outside declared phase")
        require(previous is None or start>=previous,"Request chronology")
        previous=finish


def table_audit(records):
    expected={f"{s}/{m}/{c}" for s in SOURCE_SEEDS for m in ("cnn","mlp") for c in SOURCE_CODES}
    expected.update(f"{s}/cnn/{c}" for s in TARGET_SEEDS for c in GRID)
    require(set(records)==expected, "Training grid incomplete")
    for k,record in records.items():
        curve = record["curve"]
        require([e["epoch"] for e in curve]==list(range(1,9)), "Incomplete training curve")
        require(isfinite(record["seconds"]) and record["seconds"]>0, "Invalid elapsed time")
        for e in curve:
            for split,n in (("val",N_VAL),("train",10000)):
                count = e[split+"_acc"] * n
                loss = e[split+"_loss"]
                require(0<=count<=n and abs(count-round(count))<1e-7 and isfinite(loss)
                        and loss>=0, "Invalid training metric: "+k)


def replay(root, api, table):
    trials = []
    bounds = []
    def plan_record(row):
        trials.append(row)
        bounds.append((api.last,api.prefix[0]))
    def fit(s,m,c):
        return table[f"{s}/{m}/{c}"]["curve"]
    banks=snapshots(api.for_group,fit)
    require(banks==read(root/"banks.json"),"Source memory mismatch")
    chosen, bases = {},{}
    for seed in TARGET_SEEDS:
        runs=search_one(seed,banks,api.for_group,lambda code:fit(seed,"cnn",code),plan_record)
        require(runs==read(root/"runs"/f"{seed}.json"), f"Different decision or feedback for {seed}")
        chosen[str(seed)]={k:metrics(rows) for k,rows in runs.items()}
        bases[seed]=runs["cold"][0]
        require(runs["same"][:2]==runs["frozen"][:2],"Unmatched frozen arm")
    require(read(root/"selected.json")==chosen, "Different selected winners")
    actual=lines(root/"plans.jsonl")
    when=[datetime.fromisoformat(x.pop("utc")) for x in actual]
    require(actual==trials and len(trials)==228 and when==sorted(when), "Plan mismatch")
    if read(root/"settings.json")["mode"]=="live":
        prefix=lines(root/"events.jsonl")[0]["http_attempts"]
        for p,(proposal,reflection),time in zip(actual,bounds,when):
            group=f"target/{p['seed']}/{p['group']}"
            require(group==proposal["group"]==reflection["group"],"Plan assigned to wrong arm")
            if proposal["call"]>prefix:
                require(datetime.fromisoformat(proposal["ended_utc"])<=time<=
                        datetime.fromisoformat(reflection["utc"]), "Plan outside decision window")
    comparisons={str(s):probes(s,banks,bases[s],api.for_group) for s in TARGET_SEEDS}
    require(comparisons==read(root/"probes.json") and not api.prefix,"Probe or reply mismatch")
    for trial in trials:
        if trial["round"]==2 and trial["group"] in ("cold","same","cross"):
            other=comparisons[str(trial["seed"])][trial["group"]]
            require(other["input_sha256"]==trial["input_sha256"],"Repeated input did not match")
    return banks,chosen


def check_results(root, banks, chosen, table):
    locked=check_lock(root)
    final=read(root/"evaluation.json")
    reference=read(root/"controls.json")
    require(set(locked)==set(final)==set(reference)==set(chosen),"Missing seed in final outputs")
    for s,arms in chosen.items():
        scores={c:correct(table[f"{s}/cnn/{c}"]["curve"]) for c in GRID}
        gate={v["winner"] for v in arms.values()} | {CENTER}
        base=controls(scores,banks)
        require(base==reference[s],"Enumeration mismatch: "+s)
        for control in base.values():
            for name in ("distribution","winners"):
                require(isclose(sum(control[name].values()),1,abs_tol=1e-10),"Bad probabilities")
            gate.update(control["winners"])
        require(set(final[s])==set(locked[s])==gate, "Different final candidates")
        for c,ev in final[s].items():
            require(table[f"{s}/cnn/{c}"]["sha256"]==locked[s][c], "Wrong selected weight")
            require(0<=ev["correct"]<=10000 and ev["correct"]/10000==ev["acc"]
                    and isfinite(ev["loss"]) and ev["loss"]>=0, "Invalid holdout metric")
    return sum(len(weights) for weights in locked.values())


def check_restart(root,ledger,stats,header):
    if not stats["discarded_before_restart"]:
        return
    original = Path(__file__).with_name("evidence")/"attempt1"
    require(filehash(original/"settings.json")==FIRST_HEADER and
            fingerprint(ledger[:28])==fingerprint(read_ledger(original))==FIRST_LEDGER,
            "Incorrect interruption record")
    old=read(original/"settings.json")
    for k,v in old["frozen"].items():
        if k in ("runner.py","learner.py"):
            require(filehash(original/k)==v, "Original code corrupted")
        else:
            require(header["frozen"][k]==v, "Trial design changed during recovery")
    require(filehash(root/"banks.json")==filehash(original/"banks.json"),"Source re-selection")
    require(ledger[21]["system"]==ledger[29]["system"] and
            packed(ledger[21]["request"])==packed(ledger[29]["request"]), "First prompt changed on retry")


def check_manifest(folder):
    """The optional offline submission includes a list of its original files."""
    folder=folder.resolve()
    manifest=folder/"SHA256SUMS.txt"
    rows=manifest.read_text(encoding="utf8").splitlines()
    found=set()
    for row in rows:
        expected,name=row.split("  ",1)
        file=(folder/name).resolve()
        require(folder in file.parents and file not in found and file!=manifest,
                "Invalid file list")
        require(filehash(file)==expected, "Changed file: "+name)
        found.add(file)
    require({(folder/name).resolve() for name in ("REPORT.md","README.md","run/lock.json",
            "run/evaluation.json","results/summary.json","results/reproduction.json")}<=found,
            "Incomplete file list")
    print(f"Checked all {len(found)} files in the submission manifest.")


def verify(root,weights=False,data=Path("data")):
    header=read(root/"settings.json")
    require(header["frozen"]==hashes(),"Study code or protocol changed")
    events=check_events(root)
    ledger=read_ledger(root)
    if header["mode"]=="live":
        phase_audit(events,ledger)
    bill=accounting(ledger)
    stats=read(root/"cost.json")
    require(bill["attempts"]==events[-1]["http_attempts"]==stats["llm_calls"]
            and bill["reported"]==stats["api_responses"] and bill["tokens"]==stats["token_usage"]
            and bill["cost"]==stats["cost"],"Accounting mismatch")
    check_restart(root,ledger,stats,header)
    table=read(root/"table.json")
    table_audit(table)
    with TemporaryDirectory() as tmp:
        # No key. A single missing or changed prompt fails closed.
        api=OrderedReplay(None,Path(tmp),root)
        banks,chosen=replay(root,api,table)
        require(api.discarded==stats["discarded_before_restart"]
                and api.replayed+api.discarded==bill["reported"],"Not all responses accounted for")
    count=check_results(root,banks,chosen,table)
    if weights:
        from bench import dataset, evaluate_locked
        from design import draw
        raw,pools=dataset(data)
        require({k:fingerprint(v) for k,v in pools.items()}==header["pools"],"Pool mismatch")
        require({str(s):fingerprint(draw(pools,s)) for s in SOURCE_SEEDS+TARGET_SEEDS}==header["samples"],
                "Sample split mismatch")
        require(evaluate_locked(root,raw,pools)==read(root/"evaluation.json"),"Holdout did not match")
    print(f"Verified {len(table)} fits from saved curves, 228 proposals and updates, 84 probes, "
          f"{bill['reported']} responses, {count} frozen weights. Fresh HTTP requests: 0.")
    if weights:
        print("All holdout counts and losses recomputed from the locked weights.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("run"))
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--weights",action="store_true")
    parser.add_argument("--manifest",action="store_true",help="Also check the ZIP/bundle file list")
    a=parser.parse_args()
    if a.manifest:
        check_manifest(Path(__file__).parent)
    verify(a.run,a.weights,a.data)
