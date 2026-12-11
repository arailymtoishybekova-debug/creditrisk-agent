"""Helpers used by the app: the fact check of an agent answer and the client report.
Kept outside the Streamlit script so they can be tested directly."""
from __future__ import annotations

import re
from datetime import date

from .grounding import reason_coverage, ungrounded_numbers


def fact_check(answer: str, outputs: list, explain: dict,
               question: str = "", steps: list | None = None) -> tuple[bool, str]:
    """Green/yellow check shown under every agent answer.

    - Numbers: every number must come from a tool output, the tool arguments, or the
      analyst's own question ("what if income was 20% higher" -> 20 is allowed).
    - Reasons: only checked when the agent called explain_risk in this turn. A pure
      what-if answer is not expected to list the top 3 reasons.
    - Column codes: names like EXT_SOURCE_MEAN mean the agent ignored the plain-language rule.
    """
    steps = steps or []
    known = list(outputs) + [s.get("args", {}) for s in steps] + [{"question": question}]
    bad = ungrounded_numbers(answer, known)
    explained = not steps or any(s.get("tool") == "explain_risk" for s in steps)
    codes = sorted(set(re.findall(r"\b(?:EXT_SOURCE_\w+|AMT_\w+|DAYS_\w+|NAME_\w+|[A-Z]{3,}_[A-Z_]{3,})\b", answer)))
    parts, ok = [], not bad
    if explained:
        top3 = [r["feature"] for r in explain["top_reasons"][:3]]
        cov = reason_coverage(answer, top3)
        ok = ok and cov >= 2
        parts.append(f"names {cov}/3 top reasons")
    else:
        parts.append("reasons not required (what-if answer)")
    parts.append("all numbers come from tools or your question" if not bad
                 else f"numbers not found in tool output: {', '.join(bad)}")
    if codes:
        ok = False
        parts.append(f"uses column codes instead of plain words: {', '.join(codes)}")
    return ok, "Fact check: " + "; ".join(parts) + "."


def client_report(cid: int, risk: dict, explain: dict, profile: dict, chat: list) -> str:
    """A plain-text report the analyst can attach to the application file."""
    lines = [f"# CreditRisk Agent report: client {cid}", f"Date: {date.today().isoformat()}", "",
             f"Probability of default: {risk['default_probability_percent']}% "
             f"({risk['risk_band']} risk; {risk['band_rules']})",
             f"Portfolio average: {risk['portfolio_average_percent']}%; riskier than "
             f"{risk['riskier_than_percent_of_clients']}% of clients", "", "## Main reasons (SHAP)"]
    lines += [f"{r['rank']}. {r['meaning']} = {r['client_value']}: {r['effect']} ({r['shap_log_odds']:+})"
              for r in explain["top_reasons"]]
    lines += ["", "## Application"] + [f"- {k}: {v}" for k, v in profile.items()]
    if chat:
        lines += ["", "## Questions to the agent"]
        lines += [f"**{t['role']}:** {t['content']}" for t in chat]
    lines += ["", "Decision support only: the decision stays with the analyst."]
    return "\n".join(lines)
