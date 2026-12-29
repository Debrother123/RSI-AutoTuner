import json
from unittest import TestCase
from design import SOURCE_CODES, CENTER, packed
from learner import profile
from loop import branch, snapshots, metrics, warm_first


def fake_eval(code):
    return [{"epoch":k,"val_acc":0.84 if code=="211" else 0.82,"train_acc":.85,
             "val_loss":.4,"train_loss":.3} for k in range(1,9)]


def fake_reply(prompt, data):
    x=json.loads(data)
    if "options" in x:
        code = "211" if "211" in x["options"] else next(iter(x["options"]))
        return packed(dict(code=code,forecast="升",basis="探索",reason="探测"))
    if "result" in x:
        return packed(dict(result=x["result"],lesson="仅当前",advice="复核"))
    return packed(dict(lesson="先复测",boundary="待查"))


class LoopTests(TestCase):
    def test_frozen_has_same_first_decision_but_no_local_input(self):
        prior=profile("cnn",[{c:(1590 if c=="211" else 1600) for c in SOURCE_CODES}])
        data=[]
        def reply(p,s):
            data.append(json.loads(s))
            return fake_reply(p,s)
        plans=[]
        rows=branch(4101,prior,reply,fake_eval,plans.append)
        self.assertEqual(len(plans),4)
        self.assertEqual(len(rows),5)
        self.assertEqual(len(data),8)
        self.assertEqual(rows[1]["update"]["kind"],"反向证据")
        self.assertEqual(rows[1]["update"]["after"],[1,0,1])
        self.assertTrue(data[2]["local"])
        self.assertEqual(data[0]["prior"],prior)
        self.assertTrue(all("holdout" not in packed(x) for x in data))
        data.clear()
        fixed=branch(4101,prior,reply,fake_eval,plans.append,shared=rows[:2])
        self.assertEqual(fixed[:2], rows[:2])
        self.assertEqual(len(data),6)
        self.assertTrue(all(x["local"]=={} for x in data if "options" in x))
        self.assertEqual(metrics(rows)["winner"],"211")
        self.assertEqual(metrics(rows)["avg_best"],1672)
        self.assertEqual(warm_first(prior),None)

    def test_source_accumulates_full_tables(self):
        calls=[]
        def fit(s, model, code):
            calls.append((s,model,code))
            return fake_eval(code)
        banks=snapshots(lambda group:fake_reply,fit)
        self.assertEqual(len(calls),56)
        self.assertEqual(banks["mlp"][-1]["n"],4)
        self.assertEqual(warm_first(banks["cnn"][-1]),"211")
