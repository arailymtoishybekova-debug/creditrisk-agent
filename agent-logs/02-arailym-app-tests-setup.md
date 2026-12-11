# Session 02: app, tests and setup (Toishybekova Arailym's part)

- **Tool:** Claude (Anthropic), agent session with a Linux sandbox; the student's Mac was used for
  the real setup run
- **Date:** 12 December 2026, about 02:12–02:50 (Asia/Almaty)
- **Run by:** _TODO: who ran it_. This is a summary written by the agent. Commit the full chat export
  next to it.

## Prompts from the student (shortened)
1. "Send me the code for the terminal so I can put in the API key." Then several screenshots of
   errors in Terminal.
2. "Do only Toishybekova Arailym's part." In a follow-up choice the student picked all of: improve
   her code, her commits, defense preparation, and her REFLECTION section.
3. "Not the defense preparation: do her whole part, all the code, by the requirements."

## What happened
1. **Setup on a real Mac (the README test).**
   - Hidden-input key entry with `read -rs` failed: the student pasted four lines at once, and the
     next line was read as the key. Switched to editing `.env` in TextEdit.
   - `train.py` failed with `Library not loaded: @rpath/libomp.dylib`. Homebrew was missing. Its
     installer asked for the Mac password, and the student thought typing was blocked because the
     input is invisible. After the password, `brew` was still "not found" until the "Next steps"
     PATH commands were run. Then `brew install libomp` worked, and training gave AUC 0.7675, the
     same as in the sandbox.
   - Gemini `gemini-2.5-flash` returned 404 (no longer available to new users). Switched to
     `gemini-3.5-flash-lite`. The evaluation ran: 30/30 answers named the top reasons, 2/30 had an
     ungrounded number.
   - Unzipping a newer archive over the folder replaced it: `.env`, `.venv`, the data and the
     Gemini results were lost.
2. **App changes** (DECISIONS D13): top 300 clients plus search by ID; reuse of `risk_band()`
   instead of a duplicated rule; a Portfolio and evaluation tab; report download; the unanswered
   question removed when the LLM fails.
3. **Tests:** the app tests went from 1 to 7 (26 in total). One new test failed first: an `exec` of
   part of the app script gave `__file__ is not defined`. The helpers moved to `report.py`.
4. **Setup:** added `scripts/setup.sh`, a one-command, re-runnable setup that never overwrites
   `.env`. It was tested twice on a clean copy. Added a README "Using the app" guide and a
   Troubleshooting table made from step 1.
5. **CI:** added a GitHub Actions workflow (Python 3.9 and 3.12; synthetic training; all tests; a
   scan for committed Google keys). The first key scan would have failed on the README example
   `GEMINI_API_KEY=your-key`. It was changed to match real key shapes only. It has not run on
   GitHub yet, because there is no repository yet.
6. Prepared a defense-preparation doc and REFLECTION questions. The REFLECTION draft is marked as
   a draft for Arailym to rewrite.

7. **Testing by hand on the Mac.** The student opened the app, explained client 316762 with Gemini, asked
   a what-if question and downloaded the report. From the screenshots the agent found three problems:
   a false yellow fact check, the SHAP chart sorted A–Z, and Gemini writing column codes. It fixed all
   three and added 2 tests, 28 in total (DECISIONS D14).

## What the agent could not do
- Push or commit as Arailym. Her commits must come from her own GitHub account.
- Know her personal opinion of the tools.
