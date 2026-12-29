from collections import Counter
import unittest

from design import (partition, draw, configuration, move, CENTER, SOURCE_CODES,
                    TARGET_SEEDS, SOURCE_SEEDS)


class SplitTest(unittest.TestCase):
    def test_no_reuse_between_roles_or_holdout(self):
        labels = list(range(10))*6000
        old = set(range(47000))
        pools = partition(labels, old)
        self.assertEqual(sorted(map(len, pools.values())), [4000,6000,10000,16000,24000])
        self.assertEqual(len(set().union(*pools.values())),60000)
        self.assertFalse(old.intersection(pools['holdout']))
        for seed in TARGET_SEEDS+SOURCE_SEEDS:
            train, val = draw(pools, seed)
            self.assertEqual(len(set(train)),10000)
            self.assertEqual(len(set(val)),2000)
            self.assertFalse(set(train).intersection(val))
            self.assertEqual(Counter(labels[i] for i in val),Counter({i:200 for i in range(10)}))
            self.assertEqual(draw(pools, seed), (train,val))

    def test_insufficient_fresh_data_raises(self):
        with self.assertRaises(ValueError):
            partition(list(range(10))*6000, set(range(50001)))

    def test_actions_and_space(self):
        self.assertEqual(configuration(CENTER), dict(lr=.001, dropout=.2, weight_decay=.001))
        self.assertEqual(len(SOURCE_CODES), 7)
        self.assertEqual(len({move(CENTER, k) for k in SOURCE_CODES if k!=CENTER}), 6)
        self.assertEqual(move("111","211"), move("120","220"))
        self.assertNotEqual(move("111","211"), move("011","211"))
        with self.assertRaises(ValueError):
            move("111", "202")
        with self.assertRaises(ValueError):
            configuration("10")
