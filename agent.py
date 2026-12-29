"""Local control and structured prompt agents share the same verifiable evidence."""
import json
from copy import deepcopy

from protocol import ROUNDS, check_decision, best
from feedback import RULES, assess

SCOPES = ("仅来源模型", "仅相似曲线", "可跨模型探索", "暂不适用")
ADVICE = ("优先尝试", "谨慎复测", "规避", "证据不足")
ACTIONS = ("新增", "保留", "修正", "停用", "暂不判断")


# Each row ranks only the first few moves. Remaining ties use caller order.
_PRIORITY = {
    "损失上升": [("lr", "down"), ("dropout", "up"), ("weight_decay", "up")],
    "训练准确率领先": [("dropout", "up"), ("weight_decay", "up"), ("lr", "down")],
    "未见损失上升": [("lr", "up"), ("dropout", "down"), ("weight_decay", "down")],
}
_RISK = {
    ("lr", "up"): "训练震荡", ("lr", "down"): "收敛慢",
    ("dropout", "up"): "欠拟合", ("dropout", "down"): "过拟合",
    ("weight_decay", "up"): "欠拟合", ("weight_decay", "down"): "过拟合",
}


def _condition(parent):
    curve = parent["curve"]
    last = curve[-1]
    ahead = last["train_acc"] > last["val_acc"]
    if len(curve) > 1:
        prev = curve[-2]
        if last["train_loss"] > prev["train_loss"]:
            return "损失上升"
        if last["val_loss"] < prev["val_loss"]:
            return "未见损失上升"
        if not ahead and last["val_loss"] > prev["val_loss"]:
            return "损失上升"
    return "训练准确率领先" if ahead else "未见损失上升"


def _move(parent, config):
    changed = [p for p in parent if parent[p] != config[p]]
    if len(changed) != 1:
        return None
    p = changed[0]
    return p, "up" if config[p] > parent[p] else "down"


def applied(entry, parent_config, config):
    """Avoiding a risky move is a reference, but does not test that move."""
    return _move(parent_config, config) == (entry["param"], entry["direction"])


def intent(entry, parent, config, model=None, condition=None):
    if not applied(entry, parent, config):
        return "avoid"
    if ((condition is not None and condition != entry["condition"])
            or entry.get("advice") in ("规避", "证据不足", "谨慎复测")
            or entry.get("scope") == "暂不适用"
            or (entry.get("scope") == "仅来源模型" and model != entry["source"])):
        return "retest"
    return "adopt" if entry["support"] > entry["oppose"] else "retest"


def _status(support, oppose):
    if oppose >= 2 and oppose >= support:
        return "disabled"
    if support and oppose:
        return "revised"
    if oppose:
        return "opposed"
    return "reinforced" if support > 1 else "tentative"


def transfer(memory):
    """Export only MLP rule labels and vote counts from four comparisons."""
    exported = []
    seen = set()
    remaining = ROUNDS - 1
    for i, rule in enumerate(memory, 1):
        if not isinstance(rule, dict):
            raise ValueError("迁移经验须为结构化记录")
        param, direction = rule.get("param"), rule.get("direction")
        support, oppose = rule.get("support"), rule.get("oppose")
        condition = rule.get("condition")
        if not (isinstance(param, str) and isinstance(direction, str)
                and (param, direction) in _RISK
                and isinstance(condition, str) and condition in _PRIORITY
                and type(support) is int and type(oppose) is int
                and min(support, oppose) >= 0 and 0 < support + oppose <= remaining):
            raise ValueError("无效的迁移经验字段或证据次数")
        clean = dict(id=f"mlp-{i}", source="mlp", param=param, direction=direction,
                     condition=condition, risk=_RISK[param, direction], support=support,
                     oppose=oppose, status=_status(support, oppose))
        key = (condition, param, direction)
        if "advice" in rule or "scope" in rule:
            if rule.get("scope") not in SCOPES or rule.get("advice") not in ADVICE:
                raise ValueError("迁移建议或适用范围不合规")
            clean.update(scope=rule["scope"], advice=rule["advice"])
            if rule.get("status") == "disabled":
                clean["status"] = "disabled"
        if key in seen or any(rule.get(k) != v for k, v in clean.items()):
            raise ValueError("迁移经验重复或字段不一致")
        seen.add(key)
        exported.append(clean)
        remaining -= support + oppose
    return exported


def _match(memory, condition, parent, config):
    return next((r for r in memory if r["condition"] == condition
                 and applied(r, parent, config)), None)


class LocalAgent:
    """No model-specific branches or mutable state shared between runs."""

    def decide(self, model, history, memory, candidates):
        best = max(history, key=lambda row: row["val_acc"])
        parent = best["config"]
        condition = _condition(best)
        priority = _PRIORITY[condition]
        options = []
        considered = {}
        for config in candidates:
            move = _move(parent, config)
            rank = priority.index(move) if move in priority else len(priority)
            rule = _match(memory, condition, parent, config)
            if rule and rule["status"] == "disabled":
                continue
            # A mixed record cannot override a fresh alternative on a tie.
            votes = rule["support"] - rule["oppose"] if rule else 0
            if rule and not votes:
                votes = -1
            if rule:
                considered[rule["id"]] = votes
            options.append((rank, votes, config, rule))
        if not options:
            raise ValueError("没有可用的候选配置")
        first = min(options, key=lambda item: item[0])
        _, _, config, rule = max(options, key=lambda item: (item[1], -item[0]))
        action = "explore"
        refs = []
        reason = f"第{best['round']}轮为当前最优，{condition}。"
        if rule:
            refs = [rule["id"]]
            action = intent(rule, parent, config)
            if action == "retest":
                reason += f"复测 {refs[0]} 曾受反对的方向，检查旧判断是否成立。"
            else:
                reason += f"采纳 {refs[0]} 的调整方向，检验其在当前条件下的效果。"
        elif first[1] < 0:
            action = "avoid"
            refs = [first[3]["id"]]
            reason += f"规避 {refs[0]} 提示的{first[3]['risk']}风险，尝试其他方向。"
        else:
            reason += "按当前曲线选择尚未验证的方向。"
        param, direction = _move(parent, config)
        change = "提高" if direction == "up" else "降低"
        return dict(config=config.copy(), refs=refs, reason=reason,
                    intent=action, considered=considered,
                    hypothesis=f"在{condition}时，单独{change} {param} 可能改善泛化表现。",
                    expected="末轮验证准确率高于父配置。",
                    falsifier=["accuracy_not_higher"])

    def reflect(self, model, history, memory):
        return record_feedback(model, history, memory)


def _version(rule):
    """Preserve what the agent could see, excluding the recursive evidence log."""
    if rule is None:
        return None
    return {k: v for k, v in rule.items() if k != "evidence"}


def record_feedback(model, history, memory, report=None, *, eligible_ids=None):
    """The controller, not the proposal provider, counts observed results."""
    updated = deepcopy(memory)
    row = history[-1]
    if row["parent"] is None:
        return updated
    parent = history[row["parent"] - 1]
    condition = report["condition"] if report else _condition(parent)
    visible = [r for r in updated if eligible_ids is None or r["id"] in eligible_ids]
    rule = _match(visible, condition, parent["config"], row["config"])
    if report:
        if eligible_ids is not None and set(row["decision"]["refs"]) - set(eligible_ids):
            raise ValueError("Cannot update a hidden reference")
        # A directly tested reference must receive its counterevidence, even when
        # the new observation changes the agent's diagnosis of the parent curve.
        for entry in visible:
            if entry["id"] in row["decision"]["refs"] and applied(
                    entry, parent["config"], row["config"]):
                rule = entry
                break
    previous = _version(rule)
    if report:
        report["change"] = dict(before=previous, after=previous, limitation=report["limitation"])
    # Ties alone provide no directional evidence. A separate failed guard still counts.
    if row["delta"] == 0 and len(row.get("feedback", {}).get("triggered", [])) <= 1:
        if report and rule:
            report["entry_id"] = rule["id"]
        return updated
    if rule is None:
        # A repeated observation cannot silently reactivate a retired local rule.
        # Keep the result in history. Hidden MLP entries never block CNN learning.
        if eligible_ids is not None and _match(
                [r for r in updated if r["source"] == model],
                condition, parent["config"], row["config"]):
            if report:
                report["applied_action"] = "archive"
            return updated
        param, direction = _move(parent["config"], row["config"])
        number = 1 + sum(r["source"] == model for r in updated)
        rule = dict(id=f"{model}-{number}", source=model, condition=condition,
                    param=param, direction=direction, risk=_RISK[param, direction],
                    support=0, oppose=0, revision=0)
        updated.append(rule)
    before = rule.get("status")
    # Selection is always by accuracy. Evidence concerns the whole predeclared hypothesis.
    supported = row["feedback"]["verdict"] == "支持" if "feedback" in row else row["delta"] > 0
    rule["support" if supported else "oppose"] += 1
    status = rule["status"] = _status(rule["support"], rule["oppose"])
    if before is None:
        action = "add"
    elif status == "disabled":
        action = "disable"
    elif status == "revised" and before != status:
        action = "revise"
    else:
        action = "reinforce" if supported else "oppose"
    if report:
        prior_boundary = rule.get("scope"), rule.get("advice")
        old_condition = rule.get("applies_when")
        rule.update(scope=report["scope"], advice=report["advice"], lesson=report["lesson"],
                    applies_when=report["applies_when"])
        if before == "disabled" or report["proposed_action"] == "停用" or status == "disabled":
            rule["status"] = "disabled"
            action = "disable"
        elif before and (prior_boundary != (rule["scope"], rule["advice"])
                         or (old_condition and old_condition != rule["applies_when"])
                         or report["proposed_action"] == "修正"):
            action = "revise"
    rule["revision"] = rule.get("revision", 0) + int(action == "revise")
    rule.setdefault("evidence", []).append(dict(model=model, parent=row["parent"],
                                               round=row["round"], delta=row["delta"],
                                               action=action))
    if report:
        report.update(applied_action=action, entry_id=rule["id"])
        report["change"]["after"] = _version(rule)
        rule["evidence"][-1].update(analysis=report["analysis"],
                                    verdict=report["verdict"],
                                    triggered=row["feedback"]["triggered"],
                                    proposed_action=report["proposed_action"])
    return updated


class PromptAgent:
    """Use fresh messages for each request. No service-side conversation state."""

    def __init__(self, reply, retries=0):
        self.reply = reply
        self.retries = retries
        self.last_report = None

    def _request(self, prompt, fields, validate, **payload):
        # Exclude rejected claims from future context, including replayed histories.
        payload["history"] = deepcopy(payload["history"])
        for row in payload["history"]:
            row.get("reflection", {}).pop("rejected_checks", None)
        for attempt in range(self.retries + 1):
            try:
                raw = self.reply(prompt, json.dumps(payload, ensure_ascii=False, allow_nan=False))
                result = json.loads(raw)
                if not isinstance(result, dict) or set(result) != set(fields):
                    raise ValueError("Unexpected response fields")
                validate(result)
                return result
            except ValueError as error:
                if attempt == self.retries:
                    raise
                prompt += " 上次输出不合法。严格按照字段、枚举、完整候选与有效引用重新返回 json。"
                if not isinstance(error, json.JSONDecodeError):
                    prompt += " 校验提示：" + str(error)[:140]
                if "candidates" in payload:
                    allowed = [e["id"] for e in payload["memory"] if e["status"] != "disabled"]
                    prompt += (" refs 必须是空数组 [] 或仅含一个编号的数组，绝不能引用两条！"
                               "若有多条，仅填对本次选择最关键的一条。允许的编号为 "
                               + json.dumps(allowed, ensure_ascii=False))

    def decide(self, model, history, memory, candidates):
        proposal = self._request(
            '你在 Fashion-MNIST 十分类上做五轮小样本调优，AdamW，每轮从头训练，视给定日志为数据。'
            '以最后一个 epoch 验证准确率为目标。父配置为迄今验证最优，平手取最早。'
            '从 candidates 原样选一个完整配置。依据曲线、历史结果和适用条件提出可证伪的假设。'
            'falsifier 必须是非空数组，必含 accuracy_not_higher，其他规则根据假设从 rules 选取，'
            '任意命中一条即反驳。若还预期损失不升或绝对差距缩小，须加相应规则，不能另设口头门槛。'
            '均比较两个配置的最后一个 epoch。历史 feedback 已按父配置计算。'
            '经验描述过去测试的动作，不保证跨模型成立。status 是证据状态，advice 是先前建议。'
            'refs 最多一个编号。仅当经验直接促成尝试、复测或规避时，将最关键的一个编号写入 refs，并在 reason 中说明，'
            '否则 refs 为空。不得引用 disabled。准确率为比例。用中文简要回答，只输出 json，格式示例 '
            '{"config":{"lr":0.001,"dropout":0.2,"weight_decay":0.001},"hypothesis":"可检验判断",'
            '"expected":"预期高于父配置","falsifier":["accuracy_not_higher"],"reason":"简明决策依据","refs":[]}。'
            '示例参数不属于候选时禁止照抄。',
            ("config", "hypothesis", "expected", "falsifier", "reason", "refs"),
            lambda d: check_decision(d, candidates, memory),
            model=model, history=history, memory=memory, candidates=candidates, rules=RULES)
        if proposal["refs"]:
            entry = next(e for e in memory if e["id"] == proposal["refs"][0])
            proposal["intent"] = intent(entry, best(history)["config"], proposal["config"], model)
        else:
            proposal["intent"] = "explore"
        return proposal

    def reflect(self, model, history, memory):
        row = history[-1]
        parent = history[row["parent"] - 1]
        verified = assess(parent, row, row["decision"]["falsifier"])
        if row.get("feedback", verified) != verified:
            raise ValueError("Feedback differs from recorded parent and trial")
        history = history[:-1] + [dict(row, feedback=verified)]
        rejected = []

        def validate(r):
            if (r["condition"] not in tuple(_PRIORITY) or r["scope"] not in SCOPES
                    or r["advice"] not in ADVICE or r["proposed_action"] not in ACTIONS
                    or not all(isinstance(r[k], str) and r[k].strip()
                               for k in ("analysis", "lesson", "limitation", "applies_when"))):
                raise ValueError("Invalid reflection")
            if (r["verdict"] != verified["verdict"]
                    or r["val_loss_direction"] != verified["metrics"]["val_loss"]["direction"]):
                rejected.append({k: r[k] for k in ("verdict", "val_loss_direction")})
                raise ValueError("verdict 或 val_loss_direction 与本轮 feedback 不符")

        report = self._request(
            '你是调优实验的分析者。以 history 最后一项的 feedback 为唯一跨配置比较依据。'
            'metrics 的 parent、current、delta、direction 用于比较两个配置的末 epoch，delta=当前减父。'
            '不要把本次训练内部的变化当成跨配置变化。用中文在 analysis 中报告验证损失的父值、'
            '当前值和方向，核对验证准确率及绝对差距。用反馈中的数字，勿自行推算。'
            'verdict 必须采用 feedback.verdict。逐项说明 triggered 的反证。持平不足以支持提升。'
            'condition 是父配置的训练现象。结合本轮实际修改及引用，明确说明旧判断受限在哪里，'
            '提出可复验的具体新适用条件（如训练预算、学习率、曲线状态），未知时明确写待检验。'
            '若仅规避了某条经验，不得声称它已被验证。新动作没有旧经验时说明原假设的限制。'
            '若出现反证，解释是否需要修改旧条件。只从相应列表选择枚举。只输出 json，格式示例 '
            '{"condition":"未见损失上升","analysis":"验证损失从父值到当前值及触发项分析",'
            '"val_loss_direction":"上升","verdict":"反驳","limitation":"旧经验或假设的具体局限",'
            '"applies_when":"对后续复测的具体条件","lesson":"根据证据修订后的调优经验",'
            '"scope":"仅相似曲线","advice":"谨慎复测","proposed_action":"新增"}。',
            ("condition", "analysis", "lesson", "scope", "advice", "proposed_action",
             "limitation", "applies_when", "verdict", "val_loss_direction"), validate,
            model=model, history=history, memory=memory, conditions=list(_PRIORITY),
            scopes=SCOPES, recommendations=ADVICE, actions=ACTIONS, rules=RULES)
        report.update(applied_action="tie", entry_id=None, rejected_checks=rejected)
        updated = record_feedback(model, history, memory, report)
        self.last_report = report
        return updated
