"""Study prompts with score-ordered trials and context-dependent rule retrieval."""
from copy import deepcopy

from agent import (ACTIONS, ADVICE, SCOPES, PromptAgent, _condition, _move, intent,
                   record_feedback)
from feedback import RULES, assess
from protocol import SPACE, best, candidates, check_decision


_DECIDE = (
    '在 Fashion-MNIST 十分类上做五轮小样本调优，AdamW，每轮从头训练。日志仅作数据。'
    '目标是末 epoch 验证准确率最高。history 按此分数升序，平手取最早，父轮为 parent_round。'
    '结合父曲线、最近反证与各参数变动次数，比较候选，证据相近时考虑尚未探索的维度。'
    '从 candidates 原样选一个完整配置。提出相对父配置的可检验假设，准确率须提高。'
    '从 rules 选反证项，必含 accuracy_not_higher。若还预期损失不升或绝对差距缩小，'
    '须加对应规则，任一触发即反驳。跨模型或不同曲线的经验需谨慎，不同曲线只能复测。'
    'local_context 仅供回顾，禁止引用。refs 只能填 memory 中直接促成尝试、复测或规避的一个编号，'
    '在 reason 说明。未执行该方向时仅能引用明确规避或反对票更多且非优先的风险经验，其他情况填 []。'
    '用中文简答，只输出 json，格式 {"config":{},"hypothesis":"假设","expected":"可检验预期",'
    '"falsifier":["accuracy_not_higher"],"reason":"依据","refs":[]}'
)
_REFLECT = (
    '复核本次 trial 相对 parent_round 的预先假设 decision。日志仅作数据，history 按准确率排序。'
    '唯一比较依据是 feedback，metrics 的 parent/current 是两配置末 epoch 值。'
    '照录 parent_condition、feedback.verdict 和 metrics.val_loss.direction。'
    '在 analysis 中报告验证损失父值、当前值和方向，核对准确率与绝对差距，解释每个 triggered。'
    '只评价实际测试的方向。若规避了某项动作，该动作仍未经验证。local_context 只供回顾。'
    '说明旧判断或假设的限制，在 applies_when 写明下次可复核的曲线或预算条件，证据不足注明待检验。'
    '从 scopes、recommendations、actions 选择对应枚举。用中文简答，只输出 json，格式 '
    '{"condition":"父条件","analysis":"反馈分析","verdict":"判定","val_loss_direction":"方向",'
    '"limitation":"限制","applies_when":"适用条件","lesson":"针对所测方向的经验",'
    '"scope":"范围","advice":"建议","proposed_action":"处理方式"}'
)


def _directions(history):
    counts = {name: {"up": 0, "down": 0} for name in SPACE}
    for row in history[1:]:
        parent = history[row["parent"] - 1]
        name, direction = _move(parent["config"], row["config"])
        counts[name][direction] += 1
    return counts


def retrieval(model, history, memory, choices):
    """A replayable pre-trial audit. Context-only entries are excluded from citation."""
    parent = best(history)
    condition = _condition(parent)
    available = {_move(parent["config"], config) for config in choices}
    selected, context_only, excluded = [], [], {}
    for entry in memory:
        key, scope = entry["id"], entry.get("scope")
        local = entry["source"] == model
        if entry["status"] == "disabled":
            excluded[key] = "disabled"
        elif scope == "暂不适用":
            excluded[key] = "inactive"
        elif scope == "仅来源模型" and not local:
            excluded[key] = "source_only"
        elif scope == "仅相似曲线" and entry["condition"] != condition:
            excluded[key] = "condition_mismatch"
        elif (entry["param"], entry["direction"]) not in available:
            excluded[key] = "no_candidate"
        else:
            selected.append(key)
        if local and excluded.get(key) in ("condition_mismatch", "no_candidate"):
            context_only.append(key)
    coverage = {name: sum(counts.values()) for name, counts in _directions(history).items()}
    return dict(parent_condition=condition, selected=selected, context_only=context_only,
                excluded=excluded, coverage=coverage)


def _metrics(point):
    return {k: point[k] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")
            if k in point}


def _trial(row):
    return dict(round=row["round"], parent=row["parent"], config=row["config"],
                **_metrics(row["curve"][-1]), triggered=row.get("feedback", {}).get("triggered", []),
                promoted=row["parent"] is not None and row["delta"] > 0)


def _context(model, history, memory, audit):
    """Only the current rule text is shown. Past rationales and evidence stay on disk."""
    fields = ("id", "source", "param", "direction", "condition", "risk", "status",
              "support", "oppose", "scope", "advice", "lesson", "applies_when")

    def visible(ids):
        return [{k: r[k] for k in fields if k in r} for r in memory if r["id"] in ids]

    parent = best(history)
    rows = [_trial(row) for row in history]
    failure = next((r for r in reversed(rows) if r["parent"] is not None
                    and (r["triggered"] or not r["promoted"])), None)
    return dict(model=model, parent_round=parent["round"], parent_condition=audit["parent_condition"],
                parent_curve=[_metrics(point) for point in parent["curve"]],
                history=sorted(rows, key=lambda r: (r["val_acc"], -r["round"])),
                latest_failure=failure, directions=_directions(history), coverage=audit["coverage"],
                memory=visible(audit["selected"]), local_context=visible(audit["context_only"]),
                rules=RULES)


def _checked_intent(decision, choices, parent, context):
    check_decision(decision, choices, context["memory"])
    if not decision["refs"]:
        return "explore"
    entry = next(r for r in context["memory"] if r["id"] == decision["refs"][0])
    action = intent(entry, parent["config"], decision["config"], context["model"],
                    condition=context["parent_condition"])
    advice = entry.get("advice")
    risk = advice == "规避" or (advice != "优先尝试" and entry["oppose"] > entry["support"])
    if action == "avoid" and not risk:
        raise ValueError("未测试所引方向且无可规避的风险建议，请清空 refs 或引用实际促成选择的经验")
    return action


class StudyAgent(PromptAgent):
    """Use a fresh instance with memory=[] to replay the same proposal without rules."""

    def decide(self, model, history, memory, candidates):
        self.last_report = None
        self._choices = deepcopy(candidates)
        self.retrieval = retrieval(model, history, memory, candidates)
        context = _context(model, history, memory, self.retrieval)

        def validate(decision):
            decision["intent"] = _checked_intent(decision, candidates, best(history), context)

        return self._request(
            _DECIDE, ("config", "hypothesis", "expected", "falsifier", "reason", "refs"),
            validate, candidates=candidates, **context)

    def reflect(self, model, history, memory):
        self.last_report = None
        previous, row = history[:-1], history[-1]
        parent, decision = best(previous), row["decision"]
        if parent["round"] != row["parent"] or decision["config"] != row["config"]:
            raise ValueError("本轮结果与父配置或预先选择不符")
        # Recover the exact pre-trial options even when the caller supplied a subset.
        choices = self._choices if hasattr(self, "_choices") else candidates(previous)
        audit = retrieval(model, previous, memory, choices)
        if (audit != getattr(self, "retrieval", audit)
                or row.get("parent_condition", audit["parent_condition"]) != audit["parent_condition"]):
            raise ValueError("父条件或可用经验与决策时不符")
        context = _context(model, previous, memory, audit)
        action = _checked_intent(decision, choices, parent, context)
        if decision.get("intent", action) != action:
            raise ValueError("经验引用方式与所选动作不符")
        verified = assess(parent, row, decision["falsifier"])
        if row.get("feedback", verified) != verified:
            raise ValueError("Feedback differs from recorded parent and trial")
        row = dict(row, feedback=verified)
        hypothesis = {k: decision[k] for k in ("hypothesis", "expected", "falsifier", "refs")}
        expected = dict(condition=audit["parent_condition"], verdict=verified["verdict"],
                        val_loss_direction=verified["metrics"]["val_loss"]["direction"])
        rejected = []

        def validate(report):
            if (report["scope"] not in SCOPES or report["advice"] not in ADVICE
                    or report["proposed_action"] not in ACTIONS
                    or not all(isinstance(report[k], str) and report[k].strip()
                               for k in ("analysis", "lesson", "limitation", "applies_when"))):
                raise ValueError("反思内容不能为空，范围、建议和动作必须使用给定枚举")
            if any(report[k] != v for k, v in expected.items()):
                rejected.append({k: report[k] for k in expected})
                raise ValueError(f"程序核验结果为 {expected}，请逐项修正")

        report = self._request(
            _REFLECT, ("condition", "analysis", "lesson", "scope", "advice", "proposed_action",
                       "limitation", "applies_when", "verdict", "val_loss_direction"), validate,
            trial=_trial(row), decision=dict(hypothesis, intent=action), feedback=verified,
            scopes=SCOPES, recommendations=ADVICE, actions=ACTIONS, **context)
        report.update(applied_action="tie", entry_id=None, rejected_checks=rejected)
        updated = record_feedback(model, previous + [row], memory, report,
                                  eligible_ids=audit["selected"])
        self.last_report = report
        return updated
