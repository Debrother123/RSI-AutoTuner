"""Exercise audit checks without calling a model, using the stopped source log."""
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from audit_memory import shown,matching
from design import packed
from study_client import read_ledger
from verify import OrderedReplay,unique_keys,phase_audit,check_manifest

ORIGINAL=Path(__file__).resolve().parents[1]/"evidence"/"attempt1"


class Trace(unittest.TestCase):
    def test_repeated_json_key_is_ambiguous(self):
        with self.assertRaises(ValueError):
            json.loads('{"code":"011","code":"211"}',object_pairs_hook=unique_keys)

    def test_key_order_is_not_lost_in_replay(self):
        reply=read_ledger(ORIGINAL)[1]
        data=reply["request"]
        changed=packed(dict(reversed(list(data.items()))))
        self.assertEqual(json.loads(changed),data)
        with TemporaryDirectory() as tmp:
            api=OrderedReplay(None,Path(tmp),ORIGINAL)
            ask=api.for_group(reply["group"])
            with self.assertRaisesRegex(ValueError,"Changed request order"):
                ask(reply["system"],changed)
            self.assertEqual(ask(reply["system"],packed(data)),reply["answer"])

    def test_no_probe_before_agent_lock(self):
        def stamp(x):
            return f"2026-12-29T15:30:0{x}.000000+00:00"
        events=[dict(stage="frozen",utc=stamp(0),http_attempts=0),
                dict(stage="agents_locked",utc=stamp(2),http_attempts=42),
                dict(stage="probes_done",utc=stamp(5),http_attempts=50)]
        probe=dict(call=45,group="probe/4107/same",utc=stamp(3),ended_utc=stamp(4))
        phase_audit(events,[probe])
        for altered in (dict(utc=stamp(1)),dict(call=51),dict(ended_utc=stamp(6))):
            with self.assertRaisesRegex(ValueError,"outside declared phase"):
                phase_audit(events,[dict(probe,**altered)])

    def test_manifest_rejects_an_outside_file_before_reading(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"SHA256SUMS.txt").write_text("x  ../outside.txt",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Invalid file list"):
                check_manifest(root)

    def test_paired_prompt_preserves_options_and_order(self):
        a=dict(system="json",request=dict(options={"111":"a","112":"b"},local={"k":4}))
        b=dict(system="json",request=dict(options={"111":"a","112":"b"},local={}))
        self.assertTrue(matching(a,b,"local"))
        self.assertFalse(matching(a,dict(b,system="other"),"local"))
        b["request"]["options"]={"112":"b","111":"a"}
        self.assertFalse(matching(a,b,"local"))

    def test_only_available_deferred_options_count(self):
        local={"a":{"state":"暂缓"},"b":{"state":"可复测"},"c":{"state":"暂缓"}}
        options={"011":"b","210":"a"}
        self.assertEqual(shown(local,"a",options),(["a"],True))
        self.assertEqual(shown(local,"b",options),(["a"],False))
        self.assertEqual(shown(local,"b",{"011":"b"}),([],False))
