"""在完整的 27 点 CNN 验证正确数表上，穷举含共同起点的五轮搜索。"""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product


_START = "111"
_GRID = tuple("".join(digits) for digits in product("012", repeat=3))


def _check(table):
    if set(table) != set(_GRID):
        raise ValueError("验证表须恰好覆盖 27 个配置")
    if any(type(value) is not int or value < 0 for value in table.values()):
        raise ValueError("验证正确数须为非负整数")


def choices(history, balanced=True):
    """从最早达到最高分的配置出发，按字典序列出未试的一跳邻居。"""
    if not history or history[0][0] != _START:
        raise ValueError("搜索须从 111 开始")
    seen = {code for code, _ in history}
    if len(seen) != len(history) or not seen.issubset(_GRID):
        raise ValueError("历史配置须合法且不重复")
    best = max(history, key=lambda row: row[1])[0]
    options = []
    for i in range(3):
        if balanced and len(history) == 2 and history[1][0][i] != _START[i]:
            continue
        for digit in "012":
            code = best[:i] + digit + best[i + 1:]
            if code not in seen:
                options.append(code)
    return sorted(options)


def _summarize(table, weighted_paths):
    """路径只含起点之后的四次试验，权重可为精确分数或等权计数。"""
    totals = [0] * 5
    winners, distribution = Counter(), Counter()
    paths = 0
    for path, weight in weighted_paths:
        paths += 1
        winner = _START
        score = table[winner]
        for t, code in enumerate(path, 1):
            if table[code] > table[winner]:
                winner = code
            score += table[winner]
            totals[t] += weight * table[winner]
        winners[winner] += weight
        distribution[str(score)] += weight
    total = sum(winners.values())
    totals[0] = table[_START] * total
    return {
        "paths": paths,
        "curve": [float(value / total) for value in totals],
        "avg_best": float(sum(totals) / (5 * total)),
        "winners": {code: float(weight / total) for code, weight in winners.items()},
        "distribution": {score: float(weight / total) for score, weight in distribution.items()},
    }


def exact(table, balanced=True, first=None):
    """按各节点实际候选数均分概率。指定 first 时以该首步为条件。"""
    _check(table)
    start = [(_START, table[_START])]
    if first is not None:
        if first not in choices(start, balanced):
            raise ValueError("首步须为 111 的一跳邻居")
        start.append((first, table[first]))

    def walk(history, weight):
        if len(history) == 5:
            yield [code for code, _ in history[1:]], weight
            return
        options = choices(history, balanced)
        branch_weight = weight / len(options)
        for code in options:
            yield from walk(history + [(code, table[code])], branch_weight)

    return _summarize(table, walk(start, Fraction(1)))


def exact_global(table):
    """共同起点之后，从其余 26 个配置均匀无放回抽取四次。"""
    _check(table)
    paths = permutations((code for code in _GRID if code != _START), 4)
    return _summarize(table, ((path, 1) for path in paths))
