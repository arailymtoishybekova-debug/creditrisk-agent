# CreditRisk Agent

CSS4007-ENG-5 · Group 3 · Maksym Aidana, Azat Ayana, Toishybekova Arailym

CreditRisk Agent helps a **bank credit analyst** see how likely a loan client is to default, and
**why**. A gradient-boosting model (LightGBM) scores each application. An LLM agent then calls
tools to get the score, the main SHAP reasons and "what if" scenarios, and explains them in plain
language. The analyst can ask follow-up questions in English, Russian or Kazakh.

The tool supports the analyst's decision. It does not approve or reject loans.

## What it does

| Part | Where |
|---|---|
| Default-risk model (LightGBM) and a logistic-regression baseline | `src/creditrisk/model.py` |
| SHAP explanations (TreeSHAP computed by LightGBM, `pred_contrib=True`) | `src/creditrisk/model.py`, `tools.py` |
| Agent tools: `get_client_profile`, `predict_risk`, `explain_risk`, `what_if` | `src/creditrisk/tools.py` |
| Agent loop (JSON tool-calling, works with Gemini, Ollama or the no-LLM template) | `src/creditrisk/agent.py`, `llm.py` |
| Fact check of every answer (are the top reasons named, does every number come from a tool) | `src/creditrisk/grounding.py` |
| Streamlit app for the analyst: client tab (risk, SHAP chart, what-if, chat with fact check, report download) and portfolio tab (band counts, AUC, fairness, agent evaluation) | `app/streamlit_app.py`, `src/creditrisk/report.py` |
| Model evaluation (AUC vs baseline, fairness by age) | `eval/eval_model.py` |
| Agent evaluation on 30 clients (automatic checks + two human raters) | `eval/eval_agent.py`, `eval/summarize_ratings.py` |
| Tests | `tests/` |

## Setup from a clean machine

**Quick way (macOS / Linux):** `bash scripts/setup.sh`. It creates `.venv`, installs the packages,
checks `libomp` on macOS, creates `.env` from the template (it never overwrites an existing one),
trains the model and runs the tests. It is safe to run again. Then put your key in `.env` and run
the app.

**Step by step** (also for Windows). Python 3.9 works; 3.10 or newer is recommended.

```bash
git clone <this repository> creditrisk-agent
cd creditrisk-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

### Data

1. Join the Kaggle competition [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
   and download `application_train.csv` (about 307,000 rows, 166 MB).
2. Put it at `data/application_train.csv`. The file is in `.gitignore`. Kaggle's rules do not allow
   us to redistribute it.

**Without the file, the code falls back to synthetic data.** It generates 60,000 synthetic
applications with the same column names, so the app, the tests and the demo still run. Synthetic
scores and metrics are **not real results**. When synthetic data is used, the app shows a warning
and every evaluation report says `data_source: synthetic`. The numbers we report (section
*Results*) must come from the real file.

### LLM key

Get a free key in [Google AI Studio](https://aistudio.google.com/) and put it in `.env`:

```
LLM_BACKEND=gemini
GEMINI_API_KEY=your-key
```

`.env` is in `.gitignore`. Never commit a key.

- **Backup, local model:** install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b`, then set
  `LLM_BACKEND=ollama`.
- **No LLM at all:** set `LLM_BACKEND=template`. This deterministic template is also our evaluation
  baseline.

### Run

```bash
python scripts/train.py            # trains the model and baseline, about 1-3 minutes on the real data
streamlit run app/streamlit_app.py # opens http://localhost:8501
python -m pytest -q                # 28 tests
python eval/eval_model.py          # AUC, bootstrap CI, fairness tables -> eval/results/model_eval.md
python eval/eval_agent.py --llm gemini --sleep 6   # 30 clients; --sleep for the free-tier rate limit
python eval/eval_agent.py --llm template           # the baseline
```

## Using the app

1. **Client tab.** The list shows the 300 riskiest clients in the bands you choose in the sidebar.
   Type an ID in the search box to find any other test client.
2. Read the risk card and the SHAP chart. Red bars to the right push the risk up.
3. **What if…** Move the sliders, for example income +20%, to see the new probability.
4. **Ask the agent.** Click "Explain this client" or type a question in English, Russian or
   Kazakh. Under every answer there is a fact check: green means the answer names at least 2 of
   the top 3 reasons and every number comes from a tool; yellow shows what failed. The
   "Agent trace" lists every tool call.
5. Click **Download client report** to save the score, reasons and chat as a Markdown file.
6. **Portfolio and evaluation tab.** Band counts, model AUC vs baseline, the fairness table and the
   agent evaluation summaries, all read from `eval/results/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Library not loaded: @rpath/libomp.dylib` (macOS) | LightGBM needs OpenMP: `brew install libomp`. Without Homebrew, install it from [brew.sh](https://brew.sh) first; the installer asks for your Mac password (typing is invisible). |
| `command not found: brew` right after installing Homebrew | Run the two "Next steps" commands the installer printed, e.g. `eval "$(/opt/homebrew/bin/brew shellenv)"` |
| Gemini `404 … no longer available to new users` | Model names change. Put the model the error suggests into `GEMINI_MODEL` in `.env`. |
| Gemini `429` / `RESOURCE_EXHAUSTED` | Free-tier limit. Wait, then use `--sleep 15`, or use `LLM_BACKEND=ollama`. |
| `Warning: there are non-text parts … thought_signature` | Harmless: newer Gemini models return a hidden "thinking" part; we read the text only. |
| `NotOpenSSLWarning` / `FutureWarning … Python 3.9` | Harmless on the macOS system Python 3.9. Python 3.10+ is recommended. |
| `models/creditrisk.joblib not found` | Run `python scripts/train.py` first. |
| Unzipping a new version deleted `.env`, `.venv` and results | They are not in the archive on purpose (secrets, data). Unzip into a new folder, or copy only changed files. |

## How we measure it

**Model.** We report AUC on the 20% hold-out test set (stratified, never used in training or early
stopping), compared with logistic regression. Only about 8% of clients default, so a model that
always predicts "will pay" already has about 92% accuracy. That is why we use AUC and not accuracy.
`eval_model.py` adds bootstrap 95% intervals and a fairness table by age group (stretch goal 2).
`CODE_GENDER` is **not** a model feature. It appears only in the fairness table.

**Agent.** We use 30 test clients: 10 low, 10 medium and 10 high risk, with a fixed seed.

- Automatic checks, from `eval_agent.py`:
  - **reason coverage**: the answer names at least 2 of the top 3 SHAP features;
  - **ungrounded numbers**: every number in the answer must appear in a tool output; integers below 10 are ignored;
  - **tool use**: the agent called `predict_risk` and `explain_risk`.
- Human rubric: two team members score each answer **separately** from 1 to 5. They score whether
  the reasons are correct and whether the text is clear for an analyst, and they count invented
  facts. Scores go in `eval/results/human_ratings_<engine>.csv`. Then run
  `python eval/summarize_ratings.py eval/results/human_ratings_gemini.csv`.
- The same 30 clients are run with the `template` baseline. By construction, the template always
  passes the automatic checks. The comparison that matters is therefore the human **clarity** score,
  together with the agent's ability to answer free questions and "what if" questions, which the
  template cannot do.

## Results

Model results are from the real `application_train.csv`: 246,008 training rows and 61,503 test
rows, with a default rate of 8.1% in the test set. The full tables are in
`eval/results/model_eval.md`. The Gemini run was on 12 Dec 2026. Rows marked _TODO_ need the two human raters.

| Metric | Value |
|---|---|
| LightGBM AUC (test, 95% CI) | **0.768** [0.761, 0.774] |
| Logistic regression AUC (test, 95% CI) | 0.745 [0.739, 0.752] |
| Real default rate in band low / medium / high (test) | 2.6% / 8.8% / 25.0% (30,193 / 22,536 / 8,774 clients) |
| Template baseline: coverage ≥ 2 of top 3, invented numbers | 30/30, 0 (true by construction) |
| Agent (Gemini `gemini-3.5-flash-lite`): answers naming ≥ 2 of top 3 reasons | **30/30** (all 30 name all 3) |
| Agent (Gemini): answers with a number not found in any tool output | **2/30** in run 1, **0/30** in run 2 (same 30 clients) |
| Agent (Gemini): called `predict_risk` and `explain_risk`; API errors | 30/30; 0 errors; 4.9–5.4 s per client |
| Human score, reasons correct (mean of 2 raters) | _TODO_ |
| Human score, clarity (mean of 2 raters, Gemini vs template) | _TODO_ |

## Limitations

- The Home Credit data was published in 2018 and comes from Home Credit's own clients. It is not a
  Kazakhstan bank portfolio, so the model must not be used on real clients.
- The MVP uses only `application_train.csv`. The bureau and previous-application tables are not used.
- AUC differs by age group: 0.731 for clients aged 60+ vs 0.774 for 30–44. Young clients are
  flagged "high" much more often: 25% of clients under 30 vs 4% of clients aged 60+. This follows
  the real default rates (11.3% vs 5.0%), but it is a fairness question the bank would have to
  decide on.
- Income alone barely moves the score: in a what-if test, +20% income often changes the probability
  by 0.0 points. Income enters the model mostly through the payment/income ratio.
- SHAP explains the **model**, not the real world. A feature that "increases risk" is a pattern in
  the data, not a cause.
- The fact check finds invented numbers and missing reasons. It cannot judge whether a sentence is
  misleading. That is why we also use the human rubric.
- The Gemini free tier has small daily limits. `eval_agent.py --sleep` and the Ollama backup exist
  for this reason.

## Privacy

The data has no names, ID numbers, addresses or contacts. Each row has a coded ID (`SK_ID_CURR`).
The agent sends Gemini only tool outputs: the model score, SHAP reasons and coded application
fields. It sends no raw files.

## Third-party components

LightGBM, scikit-learn, pandas, NumPy, PyArrow, Streamlit, google-genai, requests, python-dotenv,
pytest (all open source). Data: Home Credit Default Risk (Kaggle, 2018). The TreeSHAP algorithm is
by Lundberg et al., as implemented in LightGBM.

## Continuous testing

`.github/workflows/tests.yml` runs on every push on GitHub, with Python 3.9 and 3.12. It installs
the packages, trains on synthetic data, runs all tests, and fails if a Google API key is found in
the repository. It needs no secrets.

## Project process files

`PLAN.md` · `AGENTS.md` · `DECISIONS.md` · `REFLECTION.md` · `agent-logs/`
