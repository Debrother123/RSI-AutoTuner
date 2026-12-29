"""Regression tests for the recorded interruption and the audit boundary."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from design import read, fingerprint, configuration
from learner import plan
from runner import Budget, validate_resume, hashes, FIRST_LEDGER
from study_client import read_ledger
from verify import accounting

ATTEMPT=Path(__file__).resolve().parents[1]/"evidence"/"attempt1"


class Integrity(unittest.TestCase):
    def test_failed_attempts_are_charged_and_never_supplied_as_fresh_answers(self):
        logs=read_ledger(ATTEMPT)
        self.assertEqual(fingerprint(logs),FIRST_LEDGER)
        self.assertEqual(accounting(logs)["attempts"],14)
        validate_resume(ATTEMPT,hashes())
        with TemporaryDirectory() as t:
            api=Budget(None,Path(t),ATTEMPT)
            self.assertEqual(len(api.prefix),10)
            self.assertEqual(api.discarded,4)
            self.assertEqual(api.calls,14)
            api.start_ledger()
            self.assertEqual(read_ledger(t),logs)
            self.assertEqual(api.reserved,136620)
            with self.assertRaises(RuntimeError):
                api.for_group("wrong_task")("json","{}")

    def test_alias_preserves_every_original_code_and_forecast(self):
        for r in read_ledger(ATTEMPT)[21::2]:
            result=plan(lambda p,d:r["answer"],r["request"])
            self.assertEqual((result["code"],result["forecast"],result["basis"]),("211","升","来源"))
            self.assertEqual(configuration(result["code"])["lr"],.003)

    def test_changing_price_fields_duplicate_or_missing_attempt_is_detected(self):
        logs=read_ledger(ATTEMPT)
        for key,value in (("body_bytes",42),("reserve_micro",1),("call",4)):
            forged=copy.deepcopy(logs)
            forged[0][key]=value
            with self.assertRaises(ValueError):
                accounting(forged)
        for forged in [logs+logs[-1:],logs[1:]]:
            with self.assertRaises(ValueError):
                accounting(forged)

    def test_invalid_usage_is_rejected(self):
        logs=read_ledger(ATTEMPT)
        logs[1]["usage"]["prompt_cache_hit_tokens"]=10**7
        with self.assertRaises(ValueError):
            accounting(logs)
