"""用训练前选定的反证条件，比较本轮与父配置最后一个 epoch 的指标。"""
import math


RULES = {
    "accuracy_not_higher": "验证准确率未高于父配置",
    "val_loss_higher": "验证损失高于父配置",
    "abs_gap_not_smaller": "训练与验证准确率的绝对差距未缩小",
}


def check_rules(rules):
    if (not isinstance(rules, list) or "accuracy_not_higher" not in rules
            or any(not isinstance(rule, str) or rule not in RULES for rule in rules)
            or len(rules) != len(set(rules))):
        raise ValueError("反证条件须包含 accuracy_not_higher，且只能选用互不重复的已知规则")


def _last_metrics(record):
    last = record["curve"][-1]
    values = {k: float(last[k]) for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("末轮指标必须为有限数值")
    values["gap"] = values["train_acc"] - values["val_acc"]
    values["abs_gap"] = abs(values["gap"])
    return values


def compare_metrics(parent, row):
    previous, current = _last_metrics(parent), _last_metrics(row)
    metrics = {}
    for name, value in current.items():
        delta = value - previous[name]
        # 准确率在 [0, 1] 内，仅消除两次计算差距时的浮点舍入误差。
        if name in ("gap", "abs_gap") and abs(delta) <= math.ulp(1.0):
            delta = 0.0
        metrics[name] = {
            "parent": previous[name], "current": value, "delta": delta,
            "direction": "上升" if delta > 0 else "下降" if delta < 0 else "持平",
        }
    return metrics


def assess(parent, row, rules):
    check_rules(rules)
    metrics = compare_metrics(parent, row)
    hits = {
        "accuracy_not_higher": metrics["val_acc"]["delta"] <= 0,
        "val_loss_higher": metrics["val_loss"]["delta"] > 0,
        "abs_gap_not_smaller": metrics["abs_gap"]["delta"] >= 0,
    }
    triggered = [rule for rule in rules if hits[rule]]
    return {
        "parent_round": parent["round"], "metrics": metrics,
        "rules": rules.copy(), "triggered": triggered,
        "verdict": "反驳" if triggered else "支持",
    }
