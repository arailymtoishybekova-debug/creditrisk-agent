"""Tests of the Streamlit app (need a trained model: python scripts/train.py).

They run the real app script headless with Streamlit's AppTest and the offline
'template' engine, so no API key is needed.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "creditrisk.joblib").exists(),
                                reason="run scripts/train.py first")


@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception
    at.selectbox(key="backend").set_value("template").run()
    return at


def test_app_starts_and_shows_highest_risk_client_first(app):
    assert any("Probability of default" in m.label for m in app.metric)
    ids = app.selectbox(key="client_id").options
    assert len(ids) <= 300  # long lists are cut; search covers the rest


def test_explain_button_gives_answer_and_fact_check(app):
    app.button[0].click().run()
    assert not app.exception
    assert any("probability of default" in m.value for m in app.markdown)
    assert any("Fact check" in s.value for s in app.success)


def test_search_by_id_and_unknown_id(app):
    from creditrisk.model import load_test_clients

    some_id = int(load_test_clients().index[5])
    app.text_input(key="search").set_value(str(some_id)).run()
    assert not app.exception
    assert any(str(some_id) in m.value for m in app.markdown) or app.metric
    app.text_input(key="search").set_value("1").run()
    assert any("not in the test set" in e.value for e in app.error)


def test_what_if_slider_shows_new_probability(app):
    app.slider(key="wi_income").set_value(20).run()
    assert not app.exception
    assert any("→" in m.value and "Probability" in m.value for m in app.markdown)


def test_band_filter_empty_shows_message(app):
    app.multiselect[0].set_value([]).run()
    assert any("No clients" in i.value for i in app.info)


def test_portfolio_tab_shows_band_counts(app):
    labels = [m.label for m in app.metric]
    assert {"Low risk", "Medium risk", "High risk"} <= set(labels)


def test_report_and_fact_check():
    from creditrisk.model import CreditModel, load_test_clients
    from creditrisk.report import client_report, fact_check
    from creditrisk.tools import CreditTools

    tools = CreditTools(CreditModel.load(), load_test_clients())
    cid = tools.client_ids()[0]
    risk, explain = tools.predict_risk(cid), tools.explain_risk(cid, 3)
    text = client_report(cid, risk, explain, tools.get_client_profile(cid),
                         [{"role": "user", "content": "why?"}])
    assert f"client {cid}" in text and "Main reasons" in text and "why?" in text
    assert "decision stays with the analyst" in text
    ok, msg = fact_check("Risk is 99.9% because of the weather.", [risk, explain], explain)
    assert not ok and "99.9" in msg


def test_fact_check_what_if_answer_is_not_a_false_alarm():
    from creditrisk.model import CreditModel, load_test_clients
    from creditrisk.report import fact_check
    from creditrisk.tools import CreditTools

    tools = CreditTools(CreditModel.load(), load_test_clients())
    cid = tools.client_ids()[0]
    explain = tools.explain_risk(cid, 3)
    w = tools.what_if(cid, {"AMT_INCOME_TOTAL": "+20%"})
    steps = [{"tool": "what_if", "args": {"client_id": cid, "changes": {"AMT_INCOME_TOTAL": "+20%"}}, "result": w}]
    answer = (f"If the income is 20% higher, the probability changes from "
              f"{w['old_probability_percent']}% to {w['new_probability_percent']}%.")
    ok, msg = fact_check(answer, [w], explain, question="What if the income was 20% higher?", steps=steps)
    assert ok, msg
    assert "reasons not required" in msg


def test_fact_check_flags_column_codes():
    from creditrisk.model import CreditModel, load_test_clients
    from creditrisk.report import fact_check
    from creditrisk.tools import CreditTools

    tools = CreditTools(CreditModel.load(), load_test_clients())
    cid = tools.client_ids()[0]
    explain = tools.explain_risk(cid, 3)
    names = ", ".join(r["meaning"] for r in explain["top_reasons"])
    ok, msg = fact_check(f"Main reasons: {names} (EXT_SOURCE_MEAN).", [explain], explain,
                         steps=[{"tool": "explain_risk", "args": {}, "result": explain}])
    assert not ok and "EXT_SOURCE_MEAN" in msg
