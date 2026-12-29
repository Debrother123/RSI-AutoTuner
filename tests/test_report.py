"""Keep the typeset results consistent with the per-seed evidence."""
from collections import defaultdict
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from statistics import stdev, mean, median
import csv
import json
import unittest

ROOT=Path(__file__).resolve().parents[1]
GROUPS={"旧版智能体":"v3","新版空库":"cold","CNN 经验":"same","MLP 经验":"cross",
        "冻结 CNN 经验":"frozen","新版同约束随机":"random","旧版同约束随机":"free",
        "全空间随机":"wide","来源首选后随机":"rank_cnn"}


def printed(x,plus=False):
    v=x.quantize(D(".001"),rounding=ROUND_HALF_UP)
    return (("+" if plus else "") if v>0 else "")+str(v).replace("-","−")


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scores=defaultdict(dict)
        with (ROOT/"results"/"scores.csv").open(encoding="utf-8-sig",newline="") as f:
            for row in list(csv.reader(f))[1:]:
                cls.scores[row[1]][row[0]]=[D(x) for x in row[9:12]]
        cls.cells={}
        for line in (ROOT/"REPORT.md").read_text(encoding="utf8").splitlines():
            if line.startswith("|"):
                first,*cols=[s.strip().replace("**","") for s in line.strip("|").split("|")]
                cls.cells[first]=cols

    def test_all_five_round_group_means_and_standard_deviations(self):
        self.assertEqual(self.scores["rank_mlp"],self.scores["rank_cnn"])
        for label,group in GROUPS.items():
            self.assertEqual(len(self.scores[group]),12)
            columns=zip(*self.scores[group].values())
            expected=[printed(mean(v))+" ± "+printed(stdev(v)) for v in columns]
            self.assertEqual(self.cells[label],expected,label)

    def test_paired_table_including_loo(self):
        for label,method,reference in (("CNN 经验减空库","same","cold"),
             ("MLP 经验减空库","cross","cold"),("CNN 经验减冻结组","same","frozen")):
            a,b=self.scores[method],self.scores[reference]
            x=[a[s][0]-b[s][0] for s in a]
            drop=[(sum(x)-item)/11 for item in x]
            wtl=" / ".join(map(str,(sum(v>0 for v in x),x.count(0),sum(v<0 for v in x))))
            self.assertEqual(self.cells[label],[printed(mean(x),True),printed(stdev(x)),
                printed(median(x),True),wtl,printed(min(drop),True)+" 至 "+printed(max(drop),True)])

    def test_equal_fit_table_final_results_only(self):
        obj=json.loads((ROOT/"results"/"summary.json").read_text(encoding="utf8"),parse_float=D)
        eq=obj["fixed_cost"]["by_seed"]
        self.assertEqual(len(eq),12)
        self.assertEqual(self.cells["全部用于全空间随机搜索"],
                         [printed(mean(v[k] for v in eq))+"%" for k in ("best","holdout")])
        for name,k in (("CNN","same"),("MLP","cross")):
            label=f"28 次 {name} 来源训练加 60 次 CNN 调参"
            self.assertEqual(self.cells[label],
                 [printed(mean(r[i] for r in self.scores[k].values()))+"%" for i in (1,2)])
