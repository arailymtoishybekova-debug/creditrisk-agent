import json

from creditrisk.agent import CreditRiskAgent, parse_action
from creditrisk.grounding import reason_coverage, ungrounded_numbers
from creditrisk.llm import LLMError, TemplateLLM


def test_tools_never_leak_target(tools):
    cid = tools.client_ids()[0]
    for out in (tools.get_client_profile(cid), tools.predict_risk(cid), tools.explain_risk(cid)):
        assert "TARGET" not in json.dumps(out)


def test_explain_returns_sorted_reasons(tools):
    cid = tools.client_ids()[1]
    reasons = tools.explain_risk(cid, top_k=5)["top_reasons"]
    vals = [abs(r["shap_log_odds"]) for r in reasons]
    assert len(reasons) == 5 and vals == sorted(vals, reverse=True)


def test_what_if_relative_change(tools):
    cid = tools.client_ids()[2]
    out = tools.what_if(cid, {"AMT_INCOME_TOTAL": "+20%"})
    ch = out["changes"]["AMT_INCOME_TOTAL"]
    assert abs(ch["new"] - ch["old"] * 1.2) < 1
    assert "new_probability_percent" in out


def test_what_if_rejects_unknown_field(tools):
    out = tools.what_if(tools.client_ids()[0], {"TARGET": 0})
    assert "error" in out


def test_unknown_tool_and_bad_client_return_errors(tools):
    assert "error" in tools.call("drop_database", {})
    assert "error" in tools.call("predict_risk", {"client_id": 1})


def test_template_agent_end_to_end(tools):
    cid = tools.client_ids()[3]
    res = CreditRiskAgent(tools, TemplateLLM()).run(cid)
    assert [s["tool"] for s in res.steps] == ["predict_risk", "explain_risk"]
    top3 = [r["feature"] for r in tools.explain_risk(cid, 3)["top_reasons"]]
    assert reason_coverage(res.answer, top3) >= 2
    assert ungrounded_numbers(res.answer, res.tool_outputs) == []


class ScriptedLLM:
    """Fake LLM that replays fixed replies, to test the agent loop without an API."""
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, system, messages):
        self.seen.append(messages[-1]["content"])
        return self.replies.pop(0)


def test_agent_recovers_from_non_json_and_handles_fences(tools):
    cid = tools.client_ids()[0]
    llm = ScriptedLLM([
        "Sure! Let me check.",                                   # not JSON -> agent asks again
        '```json\n{"action":"tool","tool":"predict_risk","args":{"client_id":%d}}\n```' % cid,
        '{"action":"final","answer":"done"}',
    ])
    res = CreditRiskAgent(tools, llm).run(cid, "risk?")
    assert res.answer == "done" and res.steps[0]["tool"] == "predict_risk"
    assert llm.seen[1].startswith("Reply with ONE JSON")


def test_agent_step_limit(tools):
    cid = tools.client_ids()[0]
    loop = '{"action":"tool","tool":"predict_risk","args":{"client_id":%d}}' % cid
    res = CreditRiskAgent(tools, ScriptedLLM([loop] * 10), max_steps=3).run(cid)
    assert res.error == "step limit reached" and len(res.steps) == 3


def test_agent_reports_llm_failure(tools):
    class Down:
        name = "down"

        def complete(self, s, m):
            raise LLMError("429 RESOURCE_EXHAUSTED")
    res = CreditRiskAgent(tools, Down()).run(tools.client_ids()[0])
    assert res.error and "not available" in res.answer


def test_parse_action_extracts_json():
    assert parse_action('noise {"action":"final","answer":"x"} noise')["answer"] == "x"


def test_grounding_detects_invented_numbers():
    outputs = [{"default_probability_percent": 23.4, "income": 270000.0, "ratio": 0.15}]
    assert ungrounded_numbers("Risk is 23.4%, income 270 000, ratio 0.15, top 3 reasons.", outputs) == []
    assert ungrounded_numbers("Risk is 31.0% and income 500,000.", outputs) == ["31.0", "500,000"]


def test_reason_coverage_understands_russian():
    ans = "Главные причины: низкий внешний скоринг, высокий платёж к доходу и молодой возраст."
    assert reason_coverage(ans, ["EXT_SOURCE_MEAN", "ANNUITY_INCOME_RATIO", "AGE_YEARS"]) == 3
