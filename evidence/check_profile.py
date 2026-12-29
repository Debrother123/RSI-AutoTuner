"""Compare V4's profile to a separate, direct portfolio-objective implementation."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import json
import random
import sys

V4 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V4))
import learner, design, loop


CODES = ("111","011","101","110","112","121","211")
ACTIONS = ("lr:0.001→0.0003","dropout:0.2→0","weight_decay:0.001→0",
           "weight_decay:0.001→0.01","dropout:0.2→0.4","lr:0.001→0.003")
assert tuple(design.SOURCE_CODES) == CODES and design.N_VAL == 2000


def twice_rank(row):
    ordered = sorted(row, reverse=True)
    return [2 + ordered.index(x) + 6 - ordered[::-1].index(x) for x in row]


def reference(rows):
    ranks = [twice_rank(row) for row in rows]
    n = len(rows)
    cards = {}
    for j, action in enumerate(ACTIONS,1):
        d = [row[j] - row[0] for row in rows]
        votes = [len([x for x in d if x > 0]), d.count(0), len([x for x in d if x < 0])]
        cards[action] = dict(votes=votes, mean_pp=float(round(Fraction(sum(d), 20*n), 4)),
                             rank=sum(r[j] for r in ranks)/(2*n))
    def loss(ordered_indices):
        return sum(min(r[j] for j in ordered_indices) for r in ranks)
    keep = [0]
    while len(keep) < 7:
        next_loss, j = min((loss(keep+[k]), k) for k in range(1,7) if k not in keep)
        if next_loss == loss(keep):
            break
        keep.append(j)
    return dict(source="cnn", n=n, cards=cards, priority=[ACTIONS[j-1] for j in keep[1:]])


def check(rows, stats):
    tables = [dict(zip(CODES,row)) for row in rows]
    expected = reference(rows)
    got = learner.profile("cnn",tables)
    assert expected == got, (rows,expected,got)
    assert loop.warm_first(got) == (CODES[1+ACTIONS.index(got["priority"][0])] if got["priority"] else None)
    stats[len(got["priority"])] += 1


if __name__ == "__main__":
    before = {f:sha256((V4/f).read_bytes()).hexdigest() for f in ("learner.py","design.py","loop.py")}
    counts = {k:Counter() for k in ("single_permutations","single_ternary","binary_pairs","mixed_multirow")}
    for row in permutations(range(7)):
        check([row], counts["single_permutations"])
    for row in product(range(3),repeat=7):
        check([row], counts["single_ternary"])
    for rows in product(list(product((0,2000),repeat=7)),repeat=2):
        check(rows, counts["binary_pairs"])
    rng = random.Random(97431)
    for idx in range(2048):
        n = 3 + idx%2
        width = 5 if idx%4 < 2 else 2001
        rows = [[rng.randrange(width) for _ in CODES] for _ in range(n)]
        check(rows, counts["mixed_multirow"])
    center = dict.fromkeys(CODES,1000)
    bad = [[],[{}],[dict(list(center.items())[:-1])],[{**center,"222":1000}]]
    bad.extend([[{**center,"011":x}] for x in (True, None, 0.1, -1, 2001, float("nan"))])
    for case in bad:
        try:
            learner.profile("cnn",case)
        except ValueError:
            continue
        raise AssertionError("accepted invalid matrix")
    assert all(sha256((V4/f).read_bytes()).hexdigest() == h for f,h in before.items())
    note = {"cases":sum(sum(v.values()) for v in counts.values()), "rejected_invalid":len(bad),
            "positive_gain_portfolio_lengths":counts, "source_hashes":before}
    print(json.dumps(note,indent=2))
