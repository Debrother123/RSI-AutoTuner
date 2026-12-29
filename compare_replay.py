"""Compare a complete offline retraining with its archived live run."""
import argparse
import json
from pathlib import Path
from design import read, filehash, fingerprint, TARGET_SEEDS
from verify import check_events, check_lock, require, table_audit, lines


def without_time(path):
    return [{k:v for k,v in row.items() if k!="utc"} for row in lines(path)]


def compare(live,replay):
    mode,other=read(live/"settings.json"),read(replay/"settings.json")
    require(mode["mode"]=="live" and other==dict(mode,mode="replay"),"Runtime or split changed")
    check_events(live)
    check_events(replay)
    require(lines(live/"requests.jsonl")==lines(replay/"requests.jsonl"),"Replies changed")
    cost=read(replay/"cost.json")
    require(cost["api_responses"]==cost["replayed_answers"]+cost["discarded_before_restart"]
            and cost["llm_calls"]==read(live/"cost.json")["llm_calls"],"Unexpected calls")
    require(without_time(live/"plans.jsonl")==without_time(replay/"plans.jsonl"),"Different plans")
    require(check_lock(live)==check_lock(replay),"Different holdout candidates")
    names=["banks","selected","probes","controls","evaluation"]+[f"runs/{s}" for s in TARGET_SEEDS]
    for name in names:
        require(read(live/(name+".json"))==read(replay/(name+".json")),"Different "+name)
    tables=[read(p/"table.json") for p in (live,replay)]
    for rows in tables:
        table_audit(rows)
        for row in rows.values():
            row.pop("seconds")
    require(tables[0]==tables[1],"Curve or weight digest changed")
    rows=tables[1]
    for key,r in rows.items():
        if "sha256" in r:
            s,_,code=key.split("/")
            require(filehash(replay/"weights"/s/(code+".pt"))==r["sha256"],"Missing replay weight")
    return dict(mode="offline_retraining",new_http_calls=0,archived_replies_replayed=cost["replayed_answers"],
        archived_replies_excluded=cost["discarded_before_restart"],fits=len(rows),
        epochs=sum(len(r["curve"]) for r in rows.values()),target_weights=sum("sha256" in r for r in rows.values()),
        locked_weights=sum(map(len,check_lock(replay).values())),
        plans=len(without_time(replay/"plans.jsonl")),matched_files=names,
        identical_table_without_seconds_sha256=fingerprint(rows),
        identical_winners_and_probabilities_sha256=fingerprint(read(replay/"controls.json")),
        identical_holdout_sha256=fingerprint(read(replay/"evaluation.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("run"))
    p.add_argument("--replay",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(compare(args.run,args.replay),indent=2))
