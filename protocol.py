"""Search constraints shared by all groups. Scores are fractions, not percentages."""

from statistics import mean, stdev

from feedback import check_rules

ROUNDS = 5
SPACE = {"lr": (0.0003, 0.001, 0.003), "dropout": (0.0, 0.2, 0.4),
         "weight_decay": (0.0, 0.001, 0.01)}
INITIAL = {"lr": 0.001, "dropout": 0.2, "weight_decay": 0.001}


def check_seeds(seeds):
    # PyTorch's CPU generator can give identical sequences for seeds 2**32 apart.
    if (not seeds or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Use distinct integer seeds in [0, 2**32)")


def best(history):
    # max keeps the first occurrence on a tie.
    return max(history, key=lambda r: r["val_acc"])


def candidates(history):
    base = best(history)["config"]
    tried = [r["config"] for r in history]
    return [config for key, values in SPACE.items() for value in values
            if (config := {**base, key: value}) not in tried]


def check_decision(decision, choices, memory):
    if not isinstance(decision, dict):
        raise ValueError("Expected a decision object")
    config = decision.get("config")
    if config not in choices or any(type(x) not in (float, int) for x in config.values()):
        raise ValueError("Only an untried single change to the best config is allowed")
    check_rules(decision.get("falsifier"))
    for field in ("hypothesis", "reason", "expected"):
        value = decision.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing {field}")
    refs = decision.get("refs")
    active = [e["id"] for e in memory if e["status"] != "disabled"]
    if not isinstance(refs, list) or len(refs) > 1 or any(r not in active for r in refs):
        raise ValueError("Reference must identify one active entry or be empty")


def scores(history):
    curve = [best(history[:i])["val_acc"] for i in range(1, len(history) + 1)]
    return {"best_curve": curve, "avg_best": mean(curve),
            "best_round": best(history)["round"], "best_val": curve[-1],
            "gain": curve[-1] - curve[0]}


def compare(groups, evaluation):
    a, b, c = (scores(groups[group])["avg_best"] for group in "ABC")
    differences = {
        "transfer": c - b,
        "B_minus_A": b - a,
        "C_minus_A": c - a,
        "holdout_C_minus_B": evaluation["C"]["acc"] - evaluation["B"]["acc"],
        "C_round2_minus_D": groups["C"][1]["val_acc"] - groups["D"][0]["val_acc"],
    }
    # Much finer than one correct example across five validation rounds.
    return {key: round(delta, 12) for key, delta in differences.items()}


def aggregate(rows):
    """Summary of like-for-like metrics across seeds. One seed has no sample SD."""
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = {"mean": round(mean(values), 12),
                       "std": stdev(values) if len(values) > 1 else None}
    return result
