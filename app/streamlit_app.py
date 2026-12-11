"""CreditRisk Agent: Streamlit app for a bank analyst.

Run: streamlit run app/streamlit_app.py
Owner: Toishybekova Arailym (app, tests, README).
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from creditrisk.agent import CreditRiskAgent  # noqa: E402
from creditrisk.llm import LLMError, make_llm  # noqa: E402
from creditrisk.model import CreditModel, load_test_clients, risk_band  # noqa: E402
from creditrisk.report import client_report, fact_check  # noqa: E402
from creditrisk.tools import CreditTools  # noqa: E402

st.set_page_config(page_title="CreditRisk Agent", layout="wide")
BAND_COLOR = {"low": "green", "medium": "orange", "high": "red"}
RESULTS = ROOT / "eval" / "results"
MAX_LIST = 300  # a dropdown with 60,000 clients is slow in the browser; search by ID covers the rest


@st.cache_resource
def get_tools() -> CreditTools:
    return CreditTools(CreditModel.load(), load_test_clients())


@st.cache_resource
def get_llm(kind: str):
    return make_llm(kind)


@st.cache_data
def client_table() -> pd.DataFrame:
    tools = get_tools()
    ids = tools.client_ids()
    probs = [tools.probability(i) for i in ids]
    return (pd.DataFrame({"client_id": ids,
                          "probability_%": [round(100 * p, 1) for p in probs],
                          "band": [risk_band(p) for p in probs]})  # same rule as the tools, no copy
            .sort_values("probability_%", ascending=False))


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


try:
    tools = get_tools()
except FileNotFoundError as e:
    st.error(f"{e}")
    st.stop()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    backend = st.selectbox("Explanation engine", ["gemini", "ollama", "template"], key="backend",
                           help="gemini needs GEMINI_API_KEY in .env; ollama needs a local Ollama server; "
                                "template is the no-LLM baseline and works offline.")
    band_filter = st.multiselect("Risk bands", ["high", "medium", "low"], default=["high", "medium", "low"])
    if tools.model.data_source == "synthetic":
        st.warning("Synthetic demo data: data/application_train.csv was not found. "
                   "Scores are NOT real. See README → Data.")
    else:
        st.caption(f"Data: {tools.model.data_source}")
    m = tools.model.metrics
    st.caption(f"Test AUC: LightGBM {m.get('auc_lightgbm')} · baseline {m.get('auc_baseline_logreg')}")

st.title("CreditRisk Agent")
st.caption("Decision support for credit analysts: the model scores the risk of default, "
           "the agent explains it. The final decision stays with the analyst.")
tab_client, tab_portfolio = st.tabs(["Client", "Portfolio and evaluation"])

# ----------------------------------------------------------- portfolio tab
with tab_portfolio:
    table_all = client_table()
    counts = table_all["band"].value_counts().reindex(["low", "medium", "high"]).fillna(0).astype(int)
    a, b, c, d = st.columns(4)
    a.metric("Test clients", f"{len(table_all):,}")
    b.metric("Low risk", f"{counts['low']:,}")
    c.metric("Medium risk", f"{counts['medium']:,}")
    d.metric("High risk", f"{counts['high']:,}")

    model_eval = read_json(RESULTS / "model_eval.json")
    if model_eval:
        st.subheader("Model quality (test set)")
        st.dataframe(pd.DataFrame([
            {"model": "LightGBM", "AUC": model_eval["auc_lightgbm"], "95% CI": str(model_eval["auc_lightgbm_95ci"])},
            {"model": "Logistic regression (baseline)", "AUC": model_eval["auc_baseline_logreg"],
             "95% CI": str(model_eval["auc_baseline_95ci"])}]), hide_index=True)
        st.subheader("Fairness check by age group")
        st.dataframe(pd.DataFrame(model_eval["fairness_by_age"]), hide_index=True)
        if model_eval.get("data_source") != tools.model.data_source:
            st.warning("These tables were made from a different data source than the current model. "
                       "Run: python eval/eval_model.py")
    else:
        st.info("No model evaluation yet. Run: python eval/eval_model.py")

    summaries = {p.stem.replace("agent_", "").replace("_summary", ""): read_json(p)
                 for p in sorted(RESULTS.glob("agent_*_summary.json"))}
    if summaries:
        st.subheader("Agent evaluation (30 clients)")
        st.dataframe(pd.DataFrame(summaries).T)
    else:
        st.info("No agent evaluation yet. Run: python eval/eval_agent.py --llm gemini")

# -------------------------------------------------------------- client tab
with tab_client:
    table = client_table()
    table = table[table["band"].isin(band_filter)]
    search = st.text_input("Find a client by ID (SK_ID_CURR)", key="search",
                           placeholder="e.g. 100002 — or pick from the list below")
    cid = None
    if search.strip():
        if search.strip().isdigit() and int(search) in tools.clients.index:
            cid = int(search)
        else:
            st.error(f"Client '{search}' is not in the test set.")
    elif table.empty:
        st.info("No clients in the selected bands.")
    else:
        shown = table.head(MAX_LIST)
        cid = st.selectbox(f"Client, highest risk first (top {len(shown)} of {len(table):,})",
                           shown["client_id"].tolist(), key="client_id",
                           format_func=lambda i: f"{i} · {tools.probability(i):.1%}")

    if cid is not None:
        if st.session_state.get("client") != cid:
            st.session_state.client = cid
            st.session_state.chat = []

        risk = tools.predict_risk(cid)
        explain = tools.explain_risk(cid, top_k=8)
        profile = tools.get_client_profile(cid)

        c1, c2, c3 = st.columns(3)
        c1.metric("Probability of default", f"{risk['default_probability_percent']}%",
                  f"{risk['default_probability_percent'] - risk['portfolio_average_percent']:+.1f} pts vs average",
                  delta_color="inverse")
        c2.markdown(f"**Risk band**  \n:{BAND_COLOR[risk['risk_band']]}[**{risk['risk_band'].upper()}**]  \n"
                    f"<small>{risk['band_rules']}</small>", unsafe_allow_html=True)
        c3.metric("Riskier than", f"{risk['riskier_than_percent_of_clients']}% of clients")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Main reasons (SHAP)")
            reasons = pd.DataFrame(explain["top_reasons"])
            reasons["label"] = reasons["meaning"] + " = " + reasons["client_value"].astype(str)
            reasons["effect_label"] = reasons["effect"]
            # Altair keeps the SHAP order (biggest reason on top); st.bar_chart sorts labels A-Z.
            chart = alt.Chart(reasons).mark_bar().encode(
                x=alt.X("shap_log_odds:Q", title="effect on risk (log-odds)"),
                y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("effect_label:N", title=None,
                                scale=alt.Scale(domain=["increases risk", "decreases risk"],
                                                range=["#e4572e", "#2e9e5b"])),
                tooltip=["meaning", "client_value", "shap_log_odds", "effect"],
            ).properties(height=36 * len(reasons) + 40)
            st.altair_chart(chart)
            st.caption("Biggest reason on top. Red pushes the risk up, green pushes it down (log-odds units).")
        with right:
            st.subheader("Application")
            st.dataframe(pd.DataFrame(profile.items(), columns=["field", "value"]).astype(str),
                         hide_index=True, height=330)

        with st.expander("What if… (stretch goal 1)"):
            a, b, c = st.columns(3)
            inc = a.slider("Income change, %", -50, 100, 0, 5, key="wi_income")
            cred = b.slider("Loan amount change, %", -50, 50, 0, 5, key="wi_credit")
            ann = c.slider("Yearly payment change, %", -50, 50, 0, 5, key="wi_annuity")
            changes = {k: f"{v:+d}%" for k, v in
                       {"AMT_INCOME_TOTAL": inc, "AMT_CREDIT": cred, "AMT_ANNUITY": ann}.items() if v}
            if changes:
                w = tools.what_if(cid, changes)
                st.write(f"Probability: **{w['old_probability_percent']}% → {w['new_probability_percent']}%** "
                         f"({w['change_points']:+.1f} pts), band {w['old_band']} → {w['new_band']}")
            else:
                st.caption("Move a slider to see how the probability would change.")

        st.subheader("Ask the agent")
        for turn in st.session_state.chat:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                if turn.get("check"):
                    (st.success if turn["check"][0] else st.warning)(turn["check"][1])

        quick = st.button("Explain this client")
        question = st.chat_input("e.g. Why is this client high risk? What if the income was 20% higher?")
        if quick:
            question = "Why is this client this risky? Explain the main reasons."

        if question:
            st.session_state.chat.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                llm = None
                try:
                    llm = get_llm(backend)
                except (LLMError, ValueError) as e:
                    st.error(f"{e}. Switch the engine to 'template' or add the key to .env.")
                if llm is not None:
                    history = [{"role": t["role"], "content": t["content"]}
                               for t in st.session_state.chat[:-1][-6:]]
                    with st.spinner(f"Thinking with {llm.name}…"):
                        res = CreditRiskAgent(tools, llm).run(cid, question, history=history)
                    st.markdown(res.answer)
                    check = (fact_check(res.answer, res.tool_outputs, explain, question=question, steps=res.steps)
                             if res.steps else None)
                    if check:
                        (st.success if check[0] else st.warning)(check[1])
                    with st.expander(f"Agent trace: {len(res.steps)} tool call(s), engine {res.llm_name}"):
                        for s in res.steps:
                            st.markdown(f"**{s['tool']}** `{s['args']}`")
                            st.json(s["result"], expanded=False)
                    st.session_state.chat.append({"role": "assistant", "content": res.answer, "check": check})
                else:
                    st.session_state.chat.pop()  # no answer: do not keep the unanswered question

        st.download_button("Download client report (.md)",
                           client_report(cid, risk, explain, profile, st.session_state.chat),
                           file_name=f"creditrisk_client_{cid}.md", mime="text/markdown")
