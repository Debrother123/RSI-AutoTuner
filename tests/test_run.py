import unittest
import tempfile
from pathlib import Path

from runner import Budget, freeze, check_lock, validate_resume, restore
from design import save, read, filehash
from study_client import STOP_MICRO, money, read_ledger


class Gates(unittest.TestCase):
    def test_budget_including_failed_attempt_stops_before_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            api=Budget(None,root)
            api.calls=1
            api._before_send(root/"a",dict(call=1,utc="today"),b"hello")
            cost=money(read_ledger(root))
            self.assertEqual(cost["unreported_max_yuan"],cost["reserved_yuan"])
            resume=Budget(None,root/"out",root)
            self.assertEqual(resume.reserved,api.reserved)
            api.reserved=STOP_MICRO
            with self.assertRaises(RuntimeError):
                api._before_send(root/"a",dict(call=2,utc="today"),b"hello")
            self.assertEqual(len(read_ledger(root)),1)

    def test_evaluation_requires_all_locks_and_untouched_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises((FileNotFoundError,RuntimeError,ValueError)):
                check_lock(root)
            for name in ["selected","probes","controls","table","banks"]:
                save(root/(name+".json"),{})
            file=root/"weights"/"4101"/"111.pt"
            file.parent.mkdir(parents=True)
            file.write_bytes(b"sample")
            freeze(root,{"4101":{"111":filehash(file)}})
            check_lock(root)
            file.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_lock(root)

    def test_resume_rejects_finished_and_changed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            save(root/"settings.json",dict(frozen={"f":"a"},mode="live"))
            with self.assertRaises(ValueError):
                validate_resume(root,{"f":"b"})
            save(root/"evaluation.json",{})
            with self.assertRaises(ValueError):
                validate_resume(root,{"f":"a"})


    def test_resume_preserves_complete_fits_but_rejects_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            previous,root=Path(tmp)/"old", Path(tmp)/"new"
            for r in (previous,root):
                save(r/"settings.json",dict(frozen={"f":"a"},mode="live"))
            f=previous/"weights"/"4101"/"111.pt"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"complete")
            cache=Path("cache/4101/cnn")
            for c in ("111","011"):
                save(previous/cache/(c+".json"),dict(curve=[{}]*8,sha256=filehash(f)))
            restore(previous,root)
            self.assertEqual(filehash(root/"weights/4101/111.pt"),filehash(f))
            self.assertFalse((root/cache/"011.json").exists())
            save(root/"settings.json",dict(frozen={"f":"b"},mode="live"))
            with self.assertRaises(ValueError):
                restore(previous,root)
