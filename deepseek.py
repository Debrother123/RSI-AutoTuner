"""Opt-in DeepSeek API client. No implicit fallback or redirects."""
import json
import os
from datetime import datetime, timezone
from http.client import HTTPSConnection, HTTPException
from time import perf_counter, sleep


def read_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and os.name == "nt":
        try:
            import win32cred
            import pywintypes
        except ImportError:
            pass
        else:
            try:
                cred = win32cred.CredRead("RSI-AutoTuner/DeepSeek", win32cred.CRED_TYPE_GENERIC, 0)
                key = cred["CredentialBlob"].decode("utf-16-le").strip()
            except pywintypes.error as exc:
                if exc.winerror != 1168:
                    raise RuntimeError("Cannot read DeepSeek credential") from None
    if not key:
        raise RuntimeError("Configure DEEPSEEK_API_KEY or use setup_deepseek.py first")
    return key


class DeepSeek:
    attempts = 2
    options = dict(model="deepseek-flash", max_tokens=1000, temperature=0,
                   thinking={"type": "disabled"}, response_format={"type": "json_object"},
                   stream=False)
    limit = 28  # 12 proposals + 12 reflections, at most four extra attempts.

    def __init__(self, key):
        self._key = key
        self.calls = self.responses = 0
        self.usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0,
                          prompt_cache_hit_tokens=0)
        self.models = set()
        self.previous = {}
        self.replayed = 0
        self.original_logs = {}

    def load_previous(self, seed_path):
        """Reuse accepted replies only when the exact experiment input is reproduced."""
        for group in ("MLP", "B", "C"):
            path = seed_path / group
            if not (path / "api.jsonl").exists():
                continue
            rows = json.loads((path / "history.json").read_text(encoding="utf-8"))
            logs = (path / "api.jsonl").read_text(encoding="utf-8")
            self.original_logs[group] = logs
            for record in map(json.loads, logs.splitlines()):
                self.calls += 1
                if "usage" in record:
                    self.models.add(record["model"])
                    self.responses += 1
                    for k in self.usage:
                        self.usage[k] += record["usage"].get(k, 0)
                request = record["request"]
                n = len(request["history"])
                is_plan = "candidates" in request
                index = n if is_plan else n - 1
                field = "decision" if is_plan else "reflection"
                answer = rows[index].get(field) if index < len(rows) else None
                if answer:
                    answer = {k: v for k, v in answer.items()
                              if k not in ("intent", "applied_action", "entry_id", "change",
                                           "rejected_checks")}
                self.previous[group, n, is_plan] = request, answer

    def stats(self):
        return dict(llm_calls=self.calls, api_responses=self.responses, tokens=self.usage["total_tokens"],
                    token_usage=self.usage.copy(), returned_models=sorted(self.models),
                    replayed_answers=self.replayed)

    def _before_send(self, folder, log, body):
        """The separate formal client reserves a budget before any I/O."""

    def _record(self, folder, log, answer):
        with (folder / "api.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(log, ensure_ascii=False, allow_nan=False), file=f)

    def ask(self, folder, prompt, payload):
        request = json.loads(payload)
        key = folder.name, len(request.get("history", [])), "candidates" in request
        if key in self.previous:
            original, answer = self.previous.pop(key)
            if original != request:
                raise RuntimeError("Training or request diverged from prior run")
            if folder.name in self.original_logs:
                with (folder / "api.jsonl").open("x", encoding="utf-8") as stream:
                    stream.write(self.original_logs.pop(folder.name))
            if answer:
                self.replayed += 1
                return json.dumps(answer, ensure_ascii=False)
            # Force the same correction path as a rejected live reply.
            raise ValueError("Prior response failed validation")
        messages = [dict(role="system", content=prompt), dict(role="user", content=payload)]
        body = json.dumps(dict(self.options, messages=messages), ensure_ascii=False).encode()
        for attempt in range(self.attempts):
            if self.calls >= self.limit:
                raise RuntimeError("API request limit reached")
            self.calls += 1
            start = perf_counter()
            log = dict(call=self.calls, utc=datetime.now(timezone.utc).isoformat(),
                       system=prompt, request=json.loads(payload))
            self._before_send(folder, log, body)
            answer = None
            conn = HTTPSConnection("api.deepseek.com", timeout=60)
            status = 0
            try:
                conn.request("POST", "/chat/completions", body=body, headers={
                    "Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
                response = conn.getresponse()
                status = response.status
                raw = response.read()
                if status == 200:
                    data = json.loads(raw)
                    choice = data["choices"][0]
                    usage = data["usage"]
                    self.responses += 1
                    for field in self.usage:
                        self.usage[field] += usage.get(field, 0)
                    self.models.add(data["model"])
                    log.update(id=data.get("id"), model=data["model"], finish=choice["finish_reason"],
                               usage={k: usage.get(k, 0) for k in self.usage})
                    if choice["finish_reason"] != "stop":
                        raise ValueError("Incomplete JSON response")
                    answer = choice["message"].get("content") or ""
                    return answer
            except (OSError, HTTPException, json.JSONDecodeError, UnicodeDecodeError):
                status = 0
            finally:
                conn.close()
                log.update(http_status=status, seconds=round(perf_counter() - start, 3))
                self._record(folder, log, answer)
            if attempt + 1 < self.attempts and status in (0, 429, 500, 502, 503, 504):
                sleep(2 * (attempt + 1))
                continue
            raise RuntimeError(f"DeepSeek HTTP {status}" if status else "DeepSeek connection failed")
