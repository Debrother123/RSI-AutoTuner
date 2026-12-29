import unittest
from design import CENTER, SOURCE_CODES, move
from learner import profile, revise, plan, judge, collect


def table(**changes):
    vals = dict.fromkeys(SOURCE_CODES, 1600)
    vals.update(changes)
    return vals


class LearningTests(unittest.TestCase):
    def test_tie_ranks_do_not_reward_first_column(self):
        p = profile("cnn", [table()])
        self.assertFalse(p["priority"])
        self.assertEqual(len(p["cards"]), 6)
        for a in p["cards"].values():
            self.assertEqual(a["rank"], 4)
            self.assertEqual(a["votes"], [0,1,0])

    def test_complementary_sources_and_signed_evidence(self):
        a, b = move(CENTER,"011"), move(CENTER,"101")
        t = [table(**{"011":1602,"101":1599}),table(**{"011":1500,"101":1601})]
        p = profile("cnn", t)
        self.assertEqual(p["priority"],[a,b])
        self.assertEqual(p["cards"][a]["votes"],[1,0,1])
        self.assertEqual(p["cards"][a]["mean_pp"],-2.45)
        self.assertEqual(profile("cnn",[t[1]])["priority"],[b])
        with self.assertRaises(ValueError):
            profile("cnn",[{"111":1600}])

    def test_rank_priority_can_hide_a_negative_mean(self):
        p=profile("cnn",[table(**{"011":v}) for v in (1601,1500,1500,1500)])
        self.assertEqual(p["priority"],[move(CENTER,"011")])
        self.assertLess(p["cards"][p["priority"][0]]["mean_pp"],0)
        with self.assertRaises(ValueError):
            profile("mlp",[table(**{"211":.9})])

    def test_conflict_retained_locally_without_poisoning_frozen_source(self):
        key = move(CENTER, "011")
        source = profile("mlp",[table(**{"011":1640})])
        note = {"result":"降","advice":"谨慎","lesson":"当前条件下小心。"}
        event = revise(source, {}, key, -30, note)
        self.assertEqual(event["kind"],"反向证据")
        self.assertEqual(event["before"],[1,0,0])
        self.assertEqual(event["after"],[1,0,1])
        self.assertEqual(source["cards"][key]["votes"],[1,0,0])
        repeat = revise(source,{key:event},key,0,dict(note,result="平"))
        self.assertEqual(repeat["after"],[1,1,1])
        self.assertEqual(repeat["version"],3)

    def test_no_silent_fallback_or_wrong_reflection(self):
        with self.assertRaises(ValueError):
            collect(lambda p,x:'{}', "json", {}, {"code"}, lambda r: True)
        feedback = {"action":"a","result":"降"}
        with self.assertRaises(ValueError):
            judge(lambda p,x:'{"result":"升","advice":"优先","lesson":"x"}',feedback)

        with self.assertRaises(ValueError):
            judge(lambda p,x:'{"result":"降","advice":"优先","lesson":"矛盾"}',feedback)
        with self.assertRaises(ValueError):
            judge(lambda p,x:'{"result":"降","advice":"谨慎","lesson":"胡编提高10%"}',feedback)

    def test_choice_must_be_legal_and_proposed_by_model(self):
        payload = {"prior":{}, "local":{}, "options":{"001":"x","010":"y"}}
        with self.assertRaises(ValueError):
            plan(lambda p,x:'{"code":"111","forecast":"升","basis":"探索","reason":"x"}',payload)
        d = plan(lambda p,x:'{"code":"001","forecast":"平","basis":"探索","reason":"x"}',payload)
        self.assertEqual(d["code"],"001")

    def test_prior_alias_does_not_change_code_allow_illegal_or_imply_exposure(self):
        q={"prior":{"source":"cnn"},"local":{},"options":{"211":"x"}}
        reply=lambda p,x:'{"code":"211","forecast":"升","basis":"prior","reason":"示例"}'
        self.assertEqual(plan(reply,q),dict(code="211",forecast="升",basis="来源",reason="示例"))
        for bad in (dict(q,prior={}),dict(q,options={"101":"y"})):
            with self.assertRaises(ValueError):
                plan(reply,bad)
