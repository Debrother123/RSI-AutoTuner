"""Formal Flash study. Sequential requests, write-ahead accounting and exact replay."""
import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from deepseek import DeepSeek

# Peak CNY / 1M tokens as documented on 2026-12-29. A micro-yuan is 1e-6 CNY.
INPUT, OUTPUT, HIT = 2, 8, 0.04
STOP_MICRO = 9_000_000  # Leave 1 yuan untouched, require review before continuing.
LEDGER = "requests.jsonl"


def read_ledger(root):
    return [json.loads(line) for line in (Path(root) / LEDGER).read_text(
        encoding="utf-8").splitlines()]


def money(entries):
    reserves = {e["call"]: e["reserve_micro"] for e in entries if e["event"] == "reserve"}
    cost = 0
    missing = dict(reserves)
    for e in entries:
        if "usage" in e:
            u = e["usage"]
            hit = u["prompt_cache_hit_tokens"]
            cost += HIT * hit + INPUT * (u["prompt_tokens"] - hit) + OUTPUT * u["completion_tokens"]
            missing.pop(e["call"])
    return dict(usage_peak_yuan=round(cost / 1e6, 8),
                unreported_max_yuan=sum(missing.values()) / 1e6,
                reserved_yuan=sum(reserves.values()) / 1e6,
                stop_yuan=STOP_MICRO / 1e6)


class StudyClient(DeepSeek):
    """Replaying a prefix never lets B, C and ablations borrow each other's answers."""
    attempts = 4
    limit = 192

    def __init__(self, key, root, previous=None):
        super().__init__(key)
        self.root = Path(root)
        self.prefix = deque()
        self.ledger = read_ledger(previous) if previous else []
        self.reserved = 0
        self._started = False
        for e in self.ledger:
            if e["event"] == "reserve":
                self.calls += 1
                if e["call"] != self.calls or e["reserve_micro"] <= 0:
                    raise ValueError("Broken reservation sequence")
                self.reserved += e["reserve_micro"]
            elif e["event"] == "result" and "usage" in e:
                self.responses += 1
                self.models.add(e["model"])
                for k in self.usage:
                    self.usage[k] += e["usage"][k]
                self.prefix.append(e)

    def _write(self, entry):
        with (self.root / LEDGER).open("a", encoding="utf-8") as stream:
            print(json.dumps(entry, ensure_ascii=False, allow_nan=False), file=stream)
            stream.flush()
            os.fsync(stream.fileno())
        self.ledger.append(entry)

    def _before_send(self, folder, log, body):
        # Charge ALL attempts against the cap, even on failures or interrupted writes.
        # Uncached peak price, one token per UTF-8 byte plus a framing allowance.
        maximum = INPUT * (len(body) + 1024) + OUTPUT * self.options["max_tokens"]
        if self.reserved + maximum > STOP_MICRO:
            raise RuntimeError("Flash budget warning: stopped before sending. Review the ledger.")
        log["group"] = folder.relative_to(self.root).as_posix()
        self._write(dict(event="reserve", call=self.calls, group=log["group"], utc=log["utc"],
                         body_bytes=len(body), reserve_micro=maximum))
        self.reserved += maximum

    def _record(self, folder, log, answer):
        # Only the ordinary response text is retained. Never headers or hidden reasoning.
        log.pop("id", None)
        self._write(dict(log, event="result", answer=answer,
                         ended_utc=datetime.now(timezone.utc).isoformat()))
        u = log.get("usage")
        if u and (u["prompt_tokens"] > self.ledger[-2]["body_bytes"] + 1024
                  or u["completion_tokens"] > self.options["max_tokens"]):
            raise RuntimeError("Unexpected token accounting. Review before further requests.")

    def ask(self, folder, prompt, payload):
        if not self._started:
            with (self.root / LEDGER).open("x", encoding="utf-8") as stream:
                for event in self.ledger:
                    print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=stream)
            self._started = True
        if self.prefix:
            saved = self.prefix[0]
            if (saved["group"] != folder.relative_to(self.root).as_posix()
                    or saved["system"] != prompt or saved["request"] != json.loads(payload)):
                raise RuntimeError("Replay diverged from the original request")
            self.prefix.popleft()
            self.replayed += 1
            if saved["finish"] != "stop":
                raise ValueError("Incomplete JSON response")
            return saved["answer"]
        if not self._key:
            raise RuntimeError("No response available for offline replay")
        return super().ask(folder, prompt, payload)

    def stats(self):
        return dict(super().stats(), cost=money(self.ledger))
