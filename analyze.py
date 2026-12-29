"""Rebuild descriptive statistics and audit-friendly CSVs. No API, no training."""
import argparse
import csv
from collections import Counter
from math import comb
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median, stdev

from design import CENTER, TARGET_SEEDS, GRID, N_VAL, configuration, move, read, save
from loop import correct
from study_client import read_ledger, money
from audit_memory import audit

AGENTS = ["cold","same","cross","frozen","v3"]
BASELINES = ["random","free","wide","rank_cnn","rank_mlp"]
NAMES = {"cold":"无来源经验","same":"CNN 经验","cross":"MLP 经验","frozen":"冻结 CNN 经验",
         "v3":"旧版智能体","random":"同约束随机","free":"旧约束随机","wide":"全空间随机",
         "rank_cnn":"CNN 首选＋随机","rank_mlp":"MLP 首选＋随机"}
FIELDS = ("avg","best","holdout","early","later","gain")


def display(value,precision=3,signed=False):
    """Round the visible percentages consistently. Never use this to choose a winner."""
    x=Decimal(str(round(value,10))).quantize(Decimal(1).scaleb(-precision),rounding=ROUND_HALF_UP)
    return format(x,("+" if signed and x else "")+f".{precision}f") if x else f"{0:.{precision}f}"


def percent(correct_count):
    return correct_count*100/N_VAL


def terms(curve):
    """Partition AvgBest minus the common start into first and later improvements."""
    return (percent(4*(curve[1]-curve[0])/5), percent(sum(x-curve[1] for x in curve[2:])/5))


def score(record, holdout):
    weights = record["winners"] if "winners" in record else {record["winner"]:1}
    test = sum(w * holdout[c]["correct"] for c,w in weights.items())/100
    curve = record["curve"]
    first,later = terms(curve)
    return dict(avg=percent(record["avg_best"]),best=percent(curve[-1]),holdout=test,
                early=first,later=later,gain=percent(curve[-1]-curve[0]),
                curve=list(map(percent,curve)))


def wide_probs(table,k):
    """All non-center subsets of size k, with earliest among equals winning."""
    base=table[CENTER]
    by_score=Counter(v for c,v in table.items() if c!=CENTER)
    total=comb(26,k)
    p={CENTER:comb(sum(n for v,n in by_score.items() if v<=base),k)/total}
    for c,x in table.items():
        if x>base:
            lower=sum(n for v,n in by_score.items() if v<x)
            ties=by_score[x]
            p[c]=(comb(lower+ties,k)-comb(lower,k))/total/ties
    return {c:w for c,w in p.items() if w>0}


def fixed_cost(table,h):
    p7,p8=wide_probs(table,6),wide_probs(table,7)
    weights={c:(2*w+p8.get(c,0))/3 for c,w in p7.items()}
    return dict(best=percent(sum(table[c]*w for c,w in weights.items())),
                holdout=sum(h[c]["correct"]*w for c,w in weights.items())/100)


def clean(x):
    return 0 if abs(x)<1e-10 else round(x,10)


def paired(diffs):
    d=[clean(x) for x in diffs]
    leave=[(sum(d)-x)/(len(d)-1) for x in d]
    return dict(mean=mean(d),sd=stdev(d),median=median(d),wtl=[sum(x>0 for x in d),
                d.count(0),sum(x<0 for x in d)],loo=[min(leave),max(leave)],by_seed=d)


def effect(a,b,key):
    return [clean(x[key]-y[key]) for x,y in zip(a,b)]


def write_csv(path,header,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        for row in rows:
            out.writerow(clean(v) if type(v) is float else v for v in row)


def check_first(runs,p,table):
    selected = {g:runs[g][1]["code"] for g in ("cold","same","cross")}
    selected.update({"probe_"+k:v["decision"]["code"] for k,v in p.items()})
    return {g:dict(code=c,acc=percent(table[c]),gain=percent(max(0,table[c]-table[CENTER])))
            for g,c in selected.items()}


def compare_first(all_first):
    pairs=[("same","cold"),("cross","cold"),("cold","probe_cold")]
    for g in ("same","cross"):
        pairs.extend([(g,"probe_"+g+s) for s in ("","_one","_numeric")])
    result={}
    for u,v in pairs:
        a,b=([row[g] for row in all_first] for g in (u,v))
        result[u+"-"+v]=dict(changed=sum(x["code"]!=y["code"] for x,y in zip(a,b)),
            acc=paired(effect(a,b,"acc")),gain=paired(effect(a,b,"gain")))
    return result


def describe(root):
    selected,baseline,h,t,p = [read(root/(x+".json")) for x in
                               ("selected","controls","evaluation","table","probes")]
    groups=AGENTS+BASELINES
    scores={k:[] for k in groups}
    init,first,match,exact_stats,trial_rows,score_rows,probe_rows=[],[],[],[],[],[],[]
    activity={g:Counter() for g in AGENTS}
    used=set()
    for seed in TARGET_SEEDS:
        s=str(seed)
        runs=read(root/"runs"/(s+".json"))
        table={c:correct(t[f"{s}/cnn/{c}"]["curve"]) for c in GRID}
        init.append([percent(table[CENTER]),h[s][CENTER]["correct"]/100])
        first.append(check_first(runs,p[s],table))
        for condition,item in first[-1].items():
            probe_rows.append([seed,condition,item["code"],item["acc"],item["gain"]])
        pw=wide_probs(table,4)
        if pw.keys()!=baseline[s]["wide"]["winners"].keys() or any(
                abs(w-baseline[s]["wide"]["winners"][c])>1e-10 for c,w in pw.items()):
            raise ValueError("Full-space control disagrees with combinatorial check")
        match.append(fixed_cost(table,h[s]))
        for g,item in {**selected[s],**baseline[s]}.items():
            record=score(item,h[s])
            scores[g].append(record)
            score_rows.append([seed,g,NAMES[g],item.get("winner",""),*record["curve"],
                               record["avg"],record["best"],record["holdout"],record["gain"]])
        exact_stats.append({g:sum(prob for total,prob in baseline[s]["random"]["distribution"].items()
                            if int(total)<round(selected[s][g]["avg_best"]*5)) for g in AGENTS})
        for g in AGENTS:
            rows=runs[g]
            parent_best=0
            for i,row in enumerate(rows):
                used.add(f"{seed}/cnn/{row['code']}")
                parent_best=max(parent_best,row["correct"])
                parent=rows[row["parent"]-1]["code"] if i else ""
                delta=percent(row["correct"]-table[parent]) if i else ""
                d=row.get("decision") or {}
                fb=row.get("feedback",{})
                u=row.get("update",{})
                if i and not (g=="frozen" and i==1):
                    a=activity[g]
                    a["decisions"]+=1
                    a["promoted"]+=int(delta>0)
                    a["lr_high"]+=int(row["code"][0]=="2")
                    a["to_high_lr"]+=int(row["code"][0]=="2" and parent[0]!="2")
                    if u:
                        a["forecast_hit"]+=int(fb["forecast_correct"])
                        a["basis_source"]+=int(d["basis"]=="来源")
                        a["same_transition"]+=int(bool(fb["source"]))
                        a["exact_center_retest"]+=int(bool(fb["source"]) and parent==CENTER)
                        a["update_"+u["kind"]]+=1
                        a["writes"]+=int(row["writeback"])
                        a["reused_next"]+=int(row["writeback"] and i<4)
                trial_rows.append([seed,g,i+1,parent,row["code"],*configuration(row["code"]).values(),
                    percent(row["correct"]),percent(parent_best),delta,d.get("forecast",d.get("hypothesis","")),
                    fb.get("result",fb.get("verdict","")),d.get("basis",""),d.get("reason",""),u.get("kind",""),
                    u.get("state",row.get("reflection",{}).get("applied_action","")),u.get("lesson",row.get("reflection",{}).get("lesson","")),
                    "共享" if g=="frozen" and i==1 else row.get("writeback","")])
    summary={}
    for g,rows in scores.items():
        summary[g]={f:dict(mean=mean(x[f] for x in rows),sd=stdev(x[f] for x in rows)) for f in FIELDS}
        summary[g]["curve"]=[mean(v) for v in zip(*(x["curve"] for x in rows))]
    pairs=[("same","cold"),("cross","cold"),("same","frozen"),("same","cross"),
           ("same","rank_cnn"),("cross","rank_mlp"),("v3","free"),("cold","v3")]
    pairs.extend((a,b) for a in ["same","cross","cold"] for b in ["v3","random","wide","free"])
    comparisons={a+"-"+b:{f:paired(effect(scores[a],scores[b],f)) for f in FIELDS} for a,b in pairs}
    counts=Counter()
    seconds=Counter()
    for key,row in t.items():
        stage="search" if key in used else ("grid" if key.startswith("4") else key.split("/")[1])
        counts[stage]+=1
        seconds[stage]+=row["seconds"]
    cost_eq=dict(summary={k:mean(r[k] for r in match) for k in ("best","holdout")},by_seed=match,
                 diff={g:{k:paired(effect(scores[g],match,k)) for k in ("best","holdout")}
                       for g in ("same","cross")})
    info=dict(seeds=TARGET_SEEDS, start=dict(val=mean(x[0] for x in init),holdout=mean(x[1] for x in init)),
              summary=summary,comparisons=comparisons,first=compare_first(first),activity=activity,
              p_above_random={g:mean(r[g] for r in exact_stats) for g in AGENTS},fixed_cost=cost_eq,
              fits=counts,seconds=seconds,bill=money(read_ledger(root)))
    return info,trial_rows,score_rows,probe_rows


def export(root,out):
    info,trials,scores,probes=describe(root)
    memory=audit(root)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"summary.json",info)
    save(out/"feedback.json",memory)
    write_csv(out/"trials.csv",["种子","组","轮次","父编号","编号","学习率","Dropout","权重衰减",
        "验证准确率%","历史最佳%","相对父配置变化(百分点)","预测或旧版假设","实际方向或旧版判定","自报依据","理由","证据变化",
        "状态","复盘","写回本组"],trials)
    write_csv(out/"scores.csv",["种子","组","策略","胜出编号","第1轮最佳%","第2轮最佳%","第3轮最佳%",
        "第4轮最佳%","第5轮最佳%","AvgBest%","最优验证%","留出%","相对起点(百分点)"],scores)
    write_csv(out/"first.csv",["种子","条件","编号","首次提案得分%","保留起点后的增益(百分点)"],probes)
    keys=list(info["comparisons"])
    write_csv(out/"paired.csv",["比较","指标","均值","样本标准差","中位数","胜","平","负","逐一剔除最小均值",
        "逐一剔除最大均值",*TARGET_SEEDS],
        [[k,f,r["mean"],r["sd"],r["median"],*r["wtl"],*r["loo"],*r["by_seed"]]
         for k in keys for f,r in info["comparisons"][k].items()])
    for g,r in info["summary"].items():
        print(NAMES[g],*(display(r[k]["mean"]) for k in ("avg","best","holdout")))
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("run"))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    export(args.run,args.out)
