# agent-logs/

The course asks for 3–5 key sessions that show how we worked with the agents. Use real exports
only: never rewrite or invent a session.

| File | Tool | Who | What |
|---|---|---|---|
| `01-claude-build-session.md` | Claude (agent workspace) | _TODO: who ran it_ | First full build from the requirements and the proposal |
| `02-arailym-app-tests-setup.md` | Claude (agent workspace) + real Mac run | Toishybekova Arailym | App changes, tests, setup script, CI, setup problems on a real Mac |
| `03-...` | _e.g. Claude Code_ | Maksym Aidana | _e.g. training on the real data, checking AUC_ |
| `04-...` | _e.g. Codex_ | Azat Ayana | _e.g. Gemini run, fixing prompt problems_ |

How to export:
- Claude Code: `/export` inside the session, or copy the session file from `~/.claude/projects/`.
- Codex: copy the session from `~/.codex/sessions/`.
- Copilot chat in VS Code: "Export chat" from the chat panel menu.
- A claude.ai chat: copy the whole conversation, or use the share link and save the page.

Remove any API key or token from a log before you commit it.
