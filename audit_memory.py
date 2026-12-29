"""Audit which feedback was shown at each decision. Only archived JSON is read."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from design import TARGET_SEEDS, move, packed, read
from study_client import read_ledger

FIELDS = ("target_votes","state","parent","last_pp","advice","lesson")
ARMS = ("cold","same","cross","frozen")


def decisions(root):
    """For each independent V4 decision return the last (accepted) request and answer."""
    result = {}
    for e in read_ledger(root):
        if e["event"]!="result" or not e["group"].startswith("target/") or "usage" not in e:
            continue
        _,seed,group = e["group"].split("/")
        request = e["request"]
        if group not in ARMS or "options" not in request:
            continue
        key = (int(seed),group,len(request["history"])+1)
        if key in result and packed(result[key]["request"])!=packed(request):
            raise ValueError(f"Data changed on a retry at {key}")
        result[key] = e
    return result


def shown(local, action, options):
    available = set(options.values())
    pending = sorted(k for k,r in local.items() if r["state"]=="暂缓" and k in available)
    return pending, action in pending


def matching(a,b,slot):
    """Compare the successful prompt and payload in order, changing a single field."""
    def clean(e):
        return e["system"],packed({**e["request"],slot:{}})
    return clean(a)==clean(b)


def first_differences(root,logs):
    """Only compare the next action when the preceding configurations still match."""
    result=[]
    for s in TARGET_SEEDS:
        runs=read(root/"runs"/f"{s}.json")
        left,right=runs["same"],runs["frozen"]
        i=next((i for i in (2,3,4) if left[i]["code"]!=right[i]["code"]),None)
        row=dict(seed=s,first_difference=None,
            initial_only_prior_differs=all(matching(logs[s,"same",2],logs[s,g,2],"prior")
                                            for g in ("cold","cross")),
            third_only_local_differs=matching(logs[s,"same",3],logs[s,"frozen",3],"local"))
        if i is not None:
            a,b=logs[s,"same",i+1],logs[s,"frozen",i+1]
            best=max(r["correct"] for r in left[:i])
            row.update(first_difference=i+1,calls=[a["call"],b["call"]],
                only_local_differs=matching(a,b,"local"),codes=[left[i]["code"],right[i]["code"]],
                retained_difference_pp=(max(best,left[i]["correct"])-max(best,right[i]["correct"]))/20)
        result.append(row)
    return result


def audit(root):
    logs = decisions(root)
    banks = read(root/"banks.json")
    forks=first_differences(root,logs)
    stats, cases,early = {}, [], {}
    for group in ARMS:
        count=Counter()
        prior = {} if group=="cold" else banks["mlp" if group=="cross" else "cnn"][-1]
        for seed in TARGET_SEEDS:
            rows = read(root/"runs"/f"{seed}.json")[group]
            local = {}
            for r in rows[2 if group=="frozen" else 1:]:
                n, d, f, u = r["round"],r["decision"],r["feedback"],r["update"]
                key=(seed,group,n)
                entry=logs.pop(key)
                q=entry["request"]
                raw=json.loads(entry["answer"])
                parent=rows[r["parent"]-1]
                action=move(parent["code"],r["code"])
                delta=r["correct"]-parent["correct"]
                sign="升" if delta>0 else ("降" if delta<0 else "平")
                if (q["local"]!=local or q["prior"]!=prior or q["parent"]!=parent["code"]
                    or q["options"][r["code"]]!=action or f["action"]!=action
                    or raw["code"]!=r["code"] or raw["reason"]!=d["reason"]
                    or raw["forecast"]!=d["forecast"] or f["previous"]!=local.get(action)
                    or f["source"]!=prior.get("cards",{}).get(action)
                    or f["result"]!=sign or u["result"]!=sign or f["delta_pp"]!=delta/20
                    or r["writeback"]!=(group!="frozen")):
                    raise ValueError(f"Request, decision or feedback mismatch at {key}")
                if n<=3:
                    k=f"{group}/{n}/{parent['code']}->{r['code']}"
                    early.setdefault(k,[]).append(dict(seed=seed,change=delta/20))
                count["decisions"]+=1
                count["with_local"]+=bool(local)
                count["with_source"]+=bool(prior)
                count["correct_forecast"]+=int(sign==d["forecast"])
                count["forecast_"+d["forecast"]]+=1
                count["actual_"+sign]+=1
                count["same_action_in_local"]+=action in local
                count["contrary"]+=u["kind"]=="反向证据"
                available_actions=set(q["options"].values()).intersection(local)
                count["with_repeatable_option"]+=bool(available_actions)
                count["repeatable_options"]+=len(available_actions)
                count["same_action_before_last"]+=action in local and n<5
                pending,retest=shown(local,action,q["options"])
                count["with_deferred_option"]+=bool(pending)
                count["deferred_retested"]+=retest
                if pending:
                    cases.append(dict(seed=seed,group=group,round=n,call=entry["call"],
                         deferred=pending,action=action,retested=retest,delta_pp=delta/20))
                if r["writeback"]:
                    count["written"]+=1
                    local[action]={field:u[field] for field in FIELDS}
                    if n<5:
                        if logs[seed,group,n+1]["request"]["local"].get(action)!=local[action]:
                            raise ValueError(f"Update missing from next request at {key}")
                        count["seen_next"]+=1
                        count["contrary_seen_next"]+=u["kind"]=="反向证据"
        stats[group]=dict(count)
    if logs:
        raise ValueError("Unexpected extra decisions")
    total=Counter()
    for counts in stats.values():
        total.update(counts)
    return dict(by_group=stats,all_v4=dict(total),
                paired_inputs=forks,deferred_cases=cases,early_choices={k:describe_events(v) for k,v in sorted(early.items())})


def describe_events(rows):
    changes=[v["change"] for v in rows]
    return dict(count=len(rows),mean_pp=mean(changes),
                mean_retained_pp=mean(max(v,0) for v in changes),
                wtl=[sum(v>0 for v in changes),changes.count(0),sum(v<0 for v in changes)],
                events=rows)


if __name__=="__main__":
    print(json.dumps(audit(Path("run")),indent=2,ensure_ascii=False))
