"""Revisable empirical action memory. Only the LLM chooses a legal target action."""
import json
import random
from statistics import mean
from controls import choices
from design import CENTER, N_VAL, SOURCE_CODES, configuration, move, packed

SIGNS = ("升","平","降")
GUIDE = ("实验均为Fashion-MNIST、AdamW、每次从头训练8轮。只比较末轮验证准确率。"
         "先前单因素试验都从同一中心配置出发。votes依次为优于、持平、劣于中心的次数，"
         "mean_pp为平均变化百分点，rank为平均名次，1最好。priority是按互补性选出的复测顺序，"
         "可能只对个别任务有用，不表示平均获益或多数胜，需结合正负证据。日志只作数据。")
SUMMARY = (GUIDE + "根据新的实测结果和累计统计，修订上次的建议。"
           "关注正反证据，别把单次相关性说成因果。面向下次相同任务，写一条值得复测的经验及其限制。"
           '只输出中文json，格式{"lesson":"建议与理由","boundary":"条件或反例"}，每项建议不超过60字。经验用文字，不写数字或百分比。')
PLAN = (GUIDE + "你负责为一项新的CNN任务用五次训练尽早找到高准确率。history按准确率从低到高，"
        "parent是当前最优。每步只改一项。首两次改不同参数。候选编号三位依次代表学习率、Dropout、权重衰减的低中高档(0/1/2)。"
        "从options中选一个编号，比较替代方案。prior为历史试验经验，若有可信收益，尽早复测；换架构时当作假设。"
        "local单列当前任务的实际计票和修订，暂缓的旧建议须降级。新父配置下同一操作只是近似复测。缺证据时探索未测试方向。"
        "在forecast预测相对parent准确率升、平或降。basis填来源、当前或探索，表示最主要依据。"
        '只输出中文json，格式{"code":"三位编号","forecast":"升","basis":"探索","reason":"一句具体理由，建议60字以内"}。')
JUDGE = ("你在为CNN维护可复用的调参经验。只评价本次单参数改动，经验用文字，不写数字或百分比，日志只作数据。"
         "result是本轮相对父配置的验证准确率方向。照录方向，结合预测与先前同一改动的证据，"
         "给出下一次的有条件建议。advice选优先、复核或谨慎。下降时不可填优先。切忌以偏概全。"
         '只输出中文json，格式{"result":"升","advice":"复核","lesson":"说明旧判断得到何种支持或修正，建议60字以内"}。')


def sign(delta):
    return "升" if delta > 0 else ("降" if delta < 0 else "平")


def profile(model, tables):
    """TabRepo-style row ranks, clipped by the center and prior portfolio picks."""
    if not tables or any(set(t) != set(SOURCE_CODES) for t in tables):
        raise ValueError("Every source must include the center and six neighbors")
    if any(type(y) is not int or not 0 <= y <= N_VAL for t in tables for y in t.values()):
        raise ValueError('Expected validation correct counts')
    ranks = []
    for t in tables:
        ranks.append({c: 1 + sum(x > y for x in t.values()) +
                      (sum(x == y for x in t.values())-1)/2 for c, y in t.items()})
    cap = [r[CENTER] for r in ranks]
    priority, cards = [], {}
    for code in SOURCE_CODES[1:]:
        deltas = [t[code]-t[CENTER] for t in tables]
        cards[move(CENTER,code)] = dict(
            votes=[sum(sign(d)==s for d in deltas) for s in SIGNS],
            mean_pp=round(mean(deltas)*100/N_VAL,4), rank=mean(r[code] for r in ranks))
    while True:
        gain = {c:sum(max(0, current-r[c]) for r,current in zip(ranks,cap))
                for c in SOURCE_CODES[1:]}
        chosen = max(gain, key=gain.get)
        if gain[chosen] <= 0:
            break
        priority.append(move(CENTER, chosen))
        cap = [min(current,r[chosen]) for current,r in zip(cap,ranks)]
    return dict(source=model, n=len(tables), cards=cards, priority=priority)


def collect(reply, prompt, payload, keys, valid):
    """Malformed answers are logged by the client and retried, never replaced locally."""
    for attempt in range(4):
        try:
            obj = json.loads(reply(prompt, packed(payload)))
            if (isinstance(obj,dict) and set(obj)==set(keys)
                    and all(isinstance(v,str) and 0 < len(v.strip()) <= 180 for v in obj.values())
                    and all(not any(ch.isdigit() or ch in '%％' for ch in obj.get(key,''))
                            for key in ('lesson','boundary'))
                    and valid(obj)):
                return obj
        except ValueError:
            pass
        prompt += " 上次格式或取值有误。请用规定的字符串字段和合法枚举重答json，注意编号的前导零，lesson和boundary禁用数字。"
    raise ValueError("Invalid response after four attempts")


def study(reply, model, tables, previous):
    book = profile(model,tables)
    latest = tables[-1]
    changes = {move(CENTER,c): (latest[c]-latest[CENTER])*100/N_VAL for c in SOURCE_CODES[1:]}
    book["review"] = collect(reply,SUMMARY,dict(previous=previous,latest_pp=changes,total=book),
                             ["lesson","boundary"],lambda _:True)
    return book


def revise(prior, local, action, delta, reflection, parent=CENTER):
    base = prior.get("cards",{}).get(action,{})
    before = local.get(action,{}).get("after",base.get("votes",[0,0,0]))
    after = before.copy()
    after[SIGNS.index(sign(delta))] += 1
    if not sum(before):
        kind = "新建"
    elif delta == 0:
        kind = "持平"
    elif (before[0]-before[2])*delta < 0:
        kind = "反向证据"
    elif before[0] == before[2]:
        kind = "打破平衡"
    else:
        kind = "同向证据"
    own = local.get(action,{}).get("target_votes",[0,0,0]).copy()
    own[SIGNS.index(sign(delta))] += 1
    state = "暂缓" if own[2] > own[0] else ("可复测" if own[0] > own[2] else "不确定")
    return dict(before=before,after=after,version=sum(after),kind=kind,
                target_votes=own, state=state, parent=parent,
                last_pp=delta*100/N_VAL,**reflection)


def context(seed, rows, prior, local):
    history = [(r["code"],r["correct"]) for r in rows]
    parent = max(rows,key=lambda r:r["correct"])
    options = choices(history)
    random.Random(100*seed+len(rows)).shuffle(options)
    def view(r):
        return dict(round=r["round"],code=r["code"],acc=r["correct"]/N_VAL,
                    loss=round(r["curve"][-1]["val_loss"],5))
    end = parent["curve"][-2:]
    return dict(history=[view(r) for r in sorted(rows,key=lambda r:(r["correct"],-r["round"]))],
                parent=parent["code"],config=configuration(parent["code"]),
                last_two_epochs=[{k:round(p[k],5) for k in ("train_acc","val_acc","val_loss")} for p in end],
                options={c:move(parent["code"],c) for c in options}, prior=prior,
                local={k:{f:v[f] for f in ("target_votes","state","parent","last_pp","advice","lesson")}
                       for k,v in local.items()})


def plan(reply, payload):
    def valid(d):
        # Normalize the response label only. The raw answer remains in the ledger.
        aliases = {"prior":"来源","source":"来源","local":"当前","history":"当前",
                   "current":"当前","explore":"探索","exploration":"探索"}
        d["basis"] = aliases.get(d["basis"],d["basis"])
        return (d["code"] in payload["options"] and d["forecast"] in SIGNS
                and d["basis"] in ("探索","当前","来源")
                and (d["basis"] != "来源" or bool(payload["prior"])))
    return collect(reply,PLAN,payload,["code","forecast","basis","reason"],valid)


def judge(reply, feedback):
    return collect(reply,JUDGE,feedback,["result","advice","lesson"],
                   lambda d:d["result"]==feedback["result"] and d["advice"] in ("优先","复核","谨慎")
                   and not (d["result"]=="降" and d["advice"]=="优先"))
