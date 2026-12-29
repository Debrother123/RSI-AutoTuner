"""One shared center plus four observable trials. Post-lock probes never update a run."""
from copy import deepcopy
import random
from statistics import mean

from design import (CENTER, GRID, SOURCE_CODES, SOURCE_SEEDS, TARGET_SEEDS, N_VAL,
                    configuration, move, GROUPS, fingerprint)
from learner import study, context, plan, sign, judge, revise
from feedback import assess
from protocol import best, candidates
from policy import StudyAgent
from controls import exact, exact_global


def correct(curve):
    return round(curve[-1]["val_acc"] * N_VAL)


def snapshots(reply_for, fit):
    banks = {"cnn":[], "mlp":[]}
    for model, versions in banks.items():
        tables = []
        for seed in SOURCE_SEEDS:
            table = {c:correct(fit(seed,model,c)) for c in SOURCE_CODES}
            tables.append(table)
            old = versions[-1]["review"] if versions else {}
            versions.append(study(reply_for(f"source/{model}/{seed}"),model,tables,old))
    return banks


def warm_first(prior):
    if not prior["priority"]:
        return None
    return next(c for c in SOURCE_CODES[1:] if move(CENTER,c)==prior["priority"][0])


def row(n, code, fit, parent=None, decision=None):
    curve = fit(code)
    return dict(round=n, code=code, config=configuration(code), correct=correct(curve),
                val_acc=curve[-1]["val_acc"], curve=curve, decision=decision,
                parent=None if parent is None else parent["round"],
                delta=None if parent is None else curve[-1]["val_acc"]-parent["val_acc"])


def branch(seed, prior, reply, fit, log, shared=None):
    rows = deepcopy(shared) if shared else [row(1,CENTER,fit)]
    local = {}
    while len(rows)<5:
        parent = best(rows)
        payload = context(seed,rows,prior,local)
        decision = plan(reply,payload)
        code = decision["code"]
        number = len(rows)+1
        action = payload["options"][code]
        log(dict(round=number, parent=parent["round"], code=code, decision=decision,
                 input_sha256=fingerprint(payload)))
        current = row(number,code,fit,parent,decision)
        delta = current["correct"] - parent["correct"]
        meta = dict(action=action, parent=parent["code"], result=sign(delta),
                    delta_pp=delta*100/N_VAL, forecast=decision["forecast"],
                    forecast_correct=sign(delta)==decision["forecast"],
                    source=prior.get("cards",{}).get(action),
                    previous=payload["local"].get(action))
        reflection = judge(reply,meta)
        change = revise(prior,local,action,delta,reflection,parent["code"])
        current.update(feedback=meta, update=change, writeback=shared is None)
        if shared is None:
            local[action] = change
        rows.append(current)
    return rows


def legacy(reply, fit, log):
    """Use the original V3 B policy and prompts, including its unbalanced action set."""
    agent = StudyAgent(reply,retries=3)
    rows, memory = [row(1,CENTER,fit)], []
    for number in range(2,6):
        parent = best(rows)
        decision = agent.decide("cnn",deepcopy(rows),deepcopy(memory),candidates(rows))
        code = next(c for c in GRID if configuration(c)==decision["config"])
        log(dict(round=number,parent=parent["round"],code=code,decision=decision))
        current = row(number,code,fit,parent,decision)
        current["feedback"] = assess(parent,current,decision["falsifier"])
        current["parent_condition"] = agent.retrieval["parent_condition"]
        rows.append(current)
        memory = agent.reflect("cnn",deepcopy(rows),deepcopy(memory))
        current.update(reflection=agent.last_report, memory=memory)
    return rows


def metrics(rows):
    winners = [best(rows[:t]) for t in range(1,len(rows)+1)]
    curve = [r["correct"] for r in winners]
    return dict(curve=curve,avg_best=mean(curve),winner=winners[-1]["code"],
                best_round=winners[-1]["round"])


def priors(banks):
    return {"cold":{}, "same":banks["cnn"][-1], "cross":banks["mlp"][-1]}


def search_one(seed, banks, reply_for, fit, log):
    order = GROUPS.copy()
    random.Random(seed+50000).shuffle(order)
    runs = {}
    # The frozen arm branches from the same accepted first proposal and observed result.
    for group in order+["frozen"]:
        key = f"target/{seed}/{group}"
        reply = reply_for(key)
        def record(x):
            log(dict(seed=seed, group=group, **x))
        if group=="v3":
            runs[group] = legacy(reply,fit,record)
        else:
            shared = runs["same"][:2] if group=="frozen" else None
            p = priors(banks)["same" if shared else group]
            runs[group] = branch(seed,p,reply,fit,record,shared)
    return runs


def probes(seed, banks, base, reply_for):
    """First-decision interventions, including independent identical-prompt replicates."""
    conditions = priors(banks)
    for group, model in (("same","cnn"),("cross","mlp")):
        conditions[group+"_one"] = banks[model][0]
        conditions[group+"_numeric"] = {k:v for k,v in banks[model][-1].items() if k!="review"}
    names = list(conditions)
    random.Random(60000+seed).shuffle(names)
    result = {}
    for name in names:
        payload = context(seed,[base],conditions[name],{})
        d = plan(reply_for(f"probe/{seed}/{name}"),payload)
        result[name] = dict(input_sha256=fingerprint(payload), decision=d)
    return result


def controls(table, banks):
    return dict(random=exact(table), free=exact(table,balanced=False), wide=exact_global(table),
                rank_cnn=exact(table,first=warm_first(banks["cnn"][-1])),
                rank_mlp=exact(table,first=warm_first(banks["mlp"][-1])))
