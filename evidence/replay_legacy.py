"""Audit V4 using archived V3 B answers only. No model client or training imports."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys

V4 = ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "evidence" / "v3"
sys.path.insert(0, str(V4))
import loop, policy, agent, protocol, feedback
from design import configuration

for module in (loop, policy, agent, protocol, feedback):
    assert Path(module.__file__).resolve().parent == V4
    if module != loop:
        assert sha256(Path(module.__file__).read_bytes()).hexdigest() == json.loads(
            (FORMAL / "settings.json").read_text(encoding="utf8"))["source_sha256"][Path(module.__file__).name]


def digest(text):
    return sha256(text.encode("utf8")).hexdigest()


def as_payload(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def replay(seed, all_records):
    key = f"{seed}/B"
    folder = FORMAL/key
    reference = read(folder / "history.json")
    expected_memory = read(folder / "memory.json")
    expected_plans = records(folder / "plans.jsonl")
    history = [r for r in all_records if r["group"] == key and r["event"] == "result"]
    calls, codes, plans = [], [], []
    assert len(expected_memory) == 6 and expected_memory[:2] == [[], []]

    def reply(system, payload):
        item = history[len(calls)]
        expected = as_payload(item["request"])
        call = item["call"]
        assert item["system"] == system, ("system text", call)
        assert json.loads(payload) == item["request"], ("payload structure", call)
        assert payload == expected, ("serialized payload", call)
        calls.append(dict(call=call, kind="plan" if "candidates" in item["request"] else "reflection",
                          round=len(item["request"]["history"])+1,
                          system_sha256=digest(system), payload_sha256=digest(payload)))
        return item["answer"]

    def fit(code):
        source = reference[len(codes)]
        assert configuration(code) == source["config"]
        codes.append(code)
        return deepcopy(source["curve"])

    got = loop.legacy(reply, fit, plans.append)
    assert len(calls) == len(history)
    assert len(got) == len(reference) == 5
    assert len(plans) == len(expected_plans) == 4
    for plan, archived in zip(plans, expected_plans):
        for item in ("round","parent","decision"):
            assert plan[item] == archived[item], (seed, item)
        assert configuration(plan["code"]) == archived["config"]
    for i, (row, original) in enumerate(zip(got, reference)):
        computed = dict(row)
        curve = computed["curve"]
        computed["gap"] = curve[-1]["train_acc"] - curve[-1]["val_acc"]
        computed["within_trial_last_epoch_loss_delta"] = curve[-1]["val_loss"] - curve[-2]["val_loss"]
        if i:
            computed["promoted"] = computed["delta"] > 0
            assert computed["memory"] == expected_memory[i+1], ("memory", seed, i+1)
        for column in original:
            assert computed[column] == original[column], ("history", seed, i+1, column)
    assert sum(c["kind"] == "plan" for c in calls) == 4
    return dict(codes=codes, matched=len(calls), retries=len(calls)-8, history_rows=5,
                memory_updates=4, checked_calls=calls)


if __name__ == "__main__":
    records_all = records(FORMAL / "requests.jsonl")
    runs = {str(seed):replay(seed, records_all) for seed in (42,123,2026)}
    expected = read(FORMAL.parent/"legacy_checks.json")
    assert runs == expected["seeds"]
    print("V3 B matched: 26 prompt/response pairs, 12 plans and 12 memory updates.")
