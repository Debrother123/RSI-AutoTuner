import unittest
from design import GRID
from analyze import wide_probs, paired, terms, percent, score, effect, fixed_cost, display
from controls import exact_global


class DerivedMetrics(unittest.TestCase):
    def test_no_rounding_until_display(self):
        self.assertEqual(display(87.3125),"87.313")
        self.assertEqual(display(87.8625),"87.863")
        self.assertEqual(display(-.0001,3,True),"0.000")
        self.assertEqual(display(.725,2,True),"+0.73")
        self.assertEqual(display(-.725,2,True),"-0.73")

    def test_joint_wide_winner_probability_including_ties(self):
        table={c:i%5+100 for i,c in enumerate(GRID)}
        expected=exact_global(table)["winners"]
        p=wide_probs(table,4)
        self.assertEqual(set(p),set(expected))
        for c in p:
            self.assertAlmostEqual(p[c],expected[c])
        self.assertTrue(set(wide_probs(table,7))<=set(expected))
        self.assertEqual(wide_probs(dict.fromkeys(GRID,100),7),{"111":1.0})

    def test_pair_metrics_leave_one_out_and_no_noise_wins(self):
        p = paired([1,-2,1e-14,4])
        self.assertEqual(p["wtl"],[2,1,1])
        self.assertAlmostEqual(p["mean"],.75)
        self.assertAlmostEqual(p["loo"][0],-1/3)
        self.assertAlmostEqual(p["loo"][1],5/3)

    def test_early_late_decomposition_is_in_percentage_points(self):
        first,last=terms([1600,1620,1620,1640,1640])
        self.assertAlmostEqual(first,.8)
        self.assertAlmostEqual(last,.4)
        self.assertAlmostEqual(percent(1624),81.2)

    def test_weighted_holdout_and_equal_logical_budget(self):
        d={c:1500 for c in GRID}
        d["111"]=1700
        h={"111":{"correct":8220}}
        self.assertEqual(fixed_cost(d,h),dict(best=85.,holdout=82.2))
        p=score({"curve":[1700]*5,"avg_best":1700,"winners":{"111":1.0}},h)
        self.assertEqual(p["holdout"],82.2)
        self.assertEqual(p["avg"],85.)
        self.assertEqual(effect([p],[p],"avg"), [0])
