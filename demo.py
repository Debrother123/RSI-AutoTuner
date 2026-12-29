"""One five-round CNN search, with recorded DeepSeek answers. No API key."""
import argparse
from collections import deque
from pathlib import Path
from design import TARGET_SEEDS, N_VAL, configuration, read
from loop import branch, metrics
from runner import hashes
from verify import OrderedReplay



def play(root,seed,group,*,train=False,data=Path("data"),download=False):
    if seed not in TARGET_SEEDS or group not in ("same","cross","cold"):
        raise ValueError("Pick a V4 agent and a target seed")
    if read(root/"settings.json")["frozen"]!=hashes():
        raise ValueError("Protocol or experiment code changed")
    key=f"target/{seed}/{group}"
    # Never create a credential-bearing client. Only this group's records are available.
    api=OrderedReplay(None,root,root)
    api.prefix=deque(e for e in api.prefix if e["group"]==key)
    api._started=True
    reply=api.for_group(key)
    banks=read(root/"banks.json")
    prior={} if group=="cold" else banks["cnn" if group=="same" else "mlp"][-1]
    reference=read(root/"runs"/f"{seed}.json")[group]
    if train:
        from bench import dataset, samples, fresh
        raw,pools=dataset(data,download)
        pair=samples(raw,pools,seed)
    def fit(code):
        if train:
            return fresh(seed,"cnn",code,pair)[0]
        return next(r["curve"] for r in reference if r["code"]==code)
    print("调优回放",seed,group,"·", "重新训练" if train else "使用已保存曲线")
    if prior:
        print("来源总结",prior["review"]["lesson"])
    else:
        print("从空库开始，保留本轮任务的反馈。")
    def log(p):
        if train:
            print(f"开始复训第 {p['round']} 轮配置 {p['code']}",flush=True)
    rows=branch(seed,prior,reply,fit,log)
    if api.prefix or rows!=reference:
        raise RuntimeError("The observed trajectory differs from the archive")
    for r in rows:
        print(f"\n第 {r['round']} 轮  {r['code']}  验证准确率 {r['val_acc']:.2%}",configuration(r["code"]))
        if not r["decision"]:
            continue
        f,u,d=r["feedback"],r["update"],r["decision"]
        print(f"  从第 {r['parent']} 轮改动 {f['action']}，预测{d['forecast']}，实测{f['delta_pp']:+.2f} 个百分点。")
        if f["previous"]:
            old=f["previous"]
            print(f"  当时已可见同一改动的记录，父配置 {old['parent']}，变化 {old['last_pp']:+.2f} 个百分点，状态为{old['state']}。")
        print("  选参理由（模型原话）",d["reason"])
        print(f"  支持、持平、反对（合计） {u['before']} → {u['after']}，本地记录 {u['target_votes']}。")
        print(f"  反馈判定为{u['kind']}，本地状态为{u['state']}。", "末轮归档。" if r["round"]==5 else "下一轮可见。")
        print("  写入的意见（模型原话）",u["lesson"])
    outcome=metrics(rows)
    print(f"\n优胜配置 {outcome['winner']}，五轮 AvgBest {outcome['avg_best']*100/N_VAL:.3f}%。")
    print("已逐项核对保存的回答与观察，全程未调用远端模型。")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("run"))
    p.add_argument("--seed",type=int,default=4101,choices=TARGET_SEEDS)
    p.add_argument("--group",default="same",choices=("cold","same","cross"))
    p.add_argument("--train",action="store_true",help="Fit five models and verify curves")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--download",action="store_true",help="Fetch training set only with --train")
    a=p.parse_args()
    if a.download and not a.train:
        p.error("--download requires --train")
    play(a.run,a.seed,a.group,train=a.train,data=a.data,download=a.download)
