"""不需要训练或联网的随机对照检查。"""

from itertools import product
import unittest

from controls import choices, exact, exact_global


def flat(score=8):
    return {"".join(code): score for code in product("012", repeat=3)}


class ControlTests(unittest.TestCase):
    def test_choices_follow_earliest_best_and_change_one_coordinate(self):
        start = [("111", 8)]
        self.assertEqual(choices(start), ["011", "101", "110", "112", "121", "211"])
        tied = start + [("011", 8)]
        self.assertEqual(choices(tied), ["101", "110", "112", "121"])
        better = start + [("011", 9)]
        self.assertEqual(choices(better), ["001", "010", "012", "021"])
        self.assertEqual(choices(better, balanced=False), ["001", "010", "012", "021", "211"])
        # 第四轮允许从 0 直接改到 2，已试过的 111、001 不再出现。
        self.assertEqual(choices(better + [("001", 9)]), ["010", "012", "021", "211"])

    def test_flat_table(self):
        for balanced, branches in [(True, 4), (False, 5)]:
            result = exact(flat(), balanced)
            self.assertEqual(result["paths"], 6 * branches * 4 * 3)
            self.assertEqual(result["curve"], [8.0] * 5)
            self.assertEqual(result["avg_best"], 8.0)
            self.assertEqual(result["winners"], {"111": 1.0})
            self.assertEqual(result["distribution"], {"40": 1.0})

    def test_branch_probabilities_not_leaf_frequencies(self):
        table = flat()
        table["011"] = 9
        # 命中前，六个初始邻居的首次命中机会对称。命中后，分支数会改变。
        for balanced in (True, False):
            result = exact(table, balanced)
            self.assertEqual(result["curve"], [8 + t / 6 for t in range(5)])
            self.assertAlmostEqual(result["avg_best"], 8 + 1 / 3)
            self.assertEqual(result["winners"], {"111": 1 / 3, "011": 2 / 3})
            self.assertEqual(result["distribution"],
                             {"40": 1 / 3, "41": 1 / 6, "42": 1 / 6, "43": 1 / 6, "44": 1 / 6})

    def test_fixed_first_keeps_remaining_random_and_respects_balance(self):
        table = flat()
        table.update({"011": 9, "211": 10})
        result = exact(table, first="011")
        self.assertEqual(result["curve"], [8, 9, 9, 9.25, 9.5])
        self.assertEqual(result["winners"], {"011": 0.5, "211": 0.5})
        self.assertEqual(result["distribution"], {"44": 0.5, "45": 0.25, "46": 0.25})
        free = exact(table, balanced=False, first="011")
        self.assertEqual(free["curve"], [8, 9, 9.2, 9.4, 9.6])
        self.assertEqual(free["winners"], {"011": 0.4, "211": 0.6})

    def test_global_without_replacement_and_tied_maxima(self):
        table = flat(0)
        table.update({"000": 1, "222": 1})
        result = exact_global(table)
        self.assertEqual(result["paths"], 26 * 25 * 24 * 23)
        # 两个高分点在随机排列里共有 C(26,2) 种位置对，先出现的点获胜。
        self.assertEqual(result["curve"], [t * (51 - t) / 650 for t in range(5)])
        self.assertEqual(result["winners"], {"111": 231 / 325, "000": 47 / 325, "222": 47 / 325})
        self.assertEqual(result["distribution"],
                         {"0": 231 / 325, "1": 22 / 325, "2": 23 / 325,
                          "3": 24 / 325, "4": 25 / 325})
        self.assertAlmostEqual(result["avg_best"], sum(result["curve"]) / 5)

    def test_reject_invalid_tables_and_illegal_first_actions(self):
        table = flat()
        for first in ("111", "000", "113", ""):
            with self.assertRaises(ValueError):
                exact(table, first=first)
        incomplete = table.copy()
        del incomplete["000"]  # 即使此点在平坦的局部搜索中不可达，仍需检查。
        for run in (exact, exact_global):
            for bad in (incomplete, dict(table, extra=0), dict(table, **{"000": -1}),
                        dict(table, **{"000": 0.5}), dict(table, **{"000": True})):
                with self.assertRaises(ValueError):
                    run(bad)


if __name__ == "__main__":
    unittest.main()
