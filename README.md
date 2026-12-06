# Orion AI

**A multi-agent coding assistant for your terminal** — powered by free
**OpenRouter** models, **LangGraph**, **ChromaDB** retrieval, and a Textual TUI. A team of specialized models plans, builds, reviews,
and evaluates your code using real test/lint/type-check signals.

Orion plans, edits, reviews, and tests code the way a small engineering team
would. It runs in two modes:

- **Plan mode** — read-only. Orion investigates the repository and proposes a
  plan without touching a single file.
- **Build mode** — Orion writes code, runs commands you approve, reviews its own
  work, and runs your test suite.

Everything is available from the interactive TUI, headless CLI commands, a
Python library, and an optional HTTP API.

---

## Features

| | |
| --- | --- |
| 🤖 **Multi-agent pipeline** | `context → summarizer → architect → generator → reviewer → evaluator → debugger → finalize`, orchestrated with LangGraph. Real tests/lint/type checks drive the feedback loop. |
| 🧠 **Role-based models** | Different OpenRouter free models for architecture, generation, evaluation, review, debugging, and summarization — no single expensive model does everything. |
| 🧭 **Plan / build modes** | Plan mode exposes only read-only tools. Build mode adds writes, moves, deletes, and shell commands. |
| 🔍 **Repository RAG** | Incremental ChromaDB index with line-accurate chunks, hybrid vector + keyword search, and a JSON fallback store. |
| 🛡️ **Safe by default** | Workspace path sandboxing, a dangerous-command blocklist, approval policies (`ask` / `auto` / `deny`), and `--dry-run`. |
| 💻 **opencode-style TUI** | Streaming responses, plan/review/test/diff panels, tool-call cards, a command palette, and live status. |
| 🧪 **Headless & scriptable** | `orion run`, `orion plan`, `orion build`, `--json` output, and a stable event stream. |
| 🐍 **Library & server** | `from orion import Orion`, plus a FastAPI server behind an optional extra. |
| 🐳 **Docker-ready** | Multi-stage image running as a non-root user, with a Compose file for the CLI and API. |

---

## Quick start

### 1. Install

From a built wheel:

```bash
pip install orion_ai-1.0.7-py3-none-any.whl
# or directly from GitHub:
pip install https://raw.githubusercontent.com/rajbasnet123789/CLI_BASED_MULTI-RL-AGENTS/main/dist/orion_ai-1.0.7-py3-none-any.whl
```

If you already have an older Orion installed, use
`python -m pip install --upgrade <wheel>` so the new version replaces it (pip
skips reinstalling the same version number).

From source (editable):

```bash
git clone <your-repo> orion && cd orion
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev,server]"
```

With Docker:

```bash
cp .env.example .env
# set OPENROUTER_API_KEY in .env, then:
docker compose run --rm orion
```

### 2. Configure (OpenRouter free models)

Create a free API key at [openrouter.ai](https://openrouter.ai), then copy the
example config and fill it in:

```bash
cp .env.example .env
```

```dotenv
# .env
ORION_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=<your OpenRouter key>
ORION_MODEL=recursive/flint-v1.0:free
ORION_EMBEDDINGS=local
```

Role-to-model allocation (all `:free` OpenRouter models):

| Role | Model |
| --- | --- |
| Principal architect (analysis, planning) | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| Task decomposition / code generation | `recursive/flint-v1.0:free` |
| Code evaluator | `nvidia/nemotron-3-ultra-550b-a55b:free` |
| Code reviewer | `google/gemma-4-26b-a4b-it:free` |
| Debugging agent | `recursive/flint-v1.0:free` |
| Context summarization | `nvidia/nemotron-3.5-lightning:free` |

See [Models used](#models-used-openrouter-free-tier) for the full `.env`.

### 3. Run

```bash
orion                  # interactive TUI (default)
orion plan "explain the authentication flow"
orion build "add a /health endpoint and a test"
orion run "find the cause of the failing test" --mode build
```

> Run `orion doctor` if anything looks wrong — it checks dependencies,
> credentials, the workspace, and the index.

---

## Interactive TUI

Launch with `orion` (or `orion tui`). The TUI is a thin layer over the same
engine used by the CLI.

**Orion works in the directory you launch it from.** `cd` into your project
first, then run `py -3.10 -m orion`. In build mode (the default) prompts create
and edit files there and run project commands with that directory as the working
directory. The welcome panel and sidebar show the active directory. Use
`-C "D:\path\to\project"` to target another directory without `cd`.

| Key | Action |
| --- | --- |
| `Enter` | Send the task |
| `Ctrl+J` / `Shift+Enter` | Insert a newline |
| `Tab` | Toggle **plan** / **build** mode |
| `Ctrl+P` | Command palette |
| `Ctrl+N` | New session |
| `Ctrl+C` | Cancel the active run (quits when idle) |
| `F1` | Help |

Slash commands: `/plan`, `/build`, `/mode`, `/index [force]`,
`/search <query>`, `/model <name>`, `/approve`, `/sessions`, `/diff`,
`/context`, `/new`, `/clear`, `/about`, `/help`, `/quit`.

Approval prompts appear as modal dialogs when a tool wants to run a command.
Choose **Allow**, **Always** (switch to `auto`), or **Deny**.

---

## CLI reference

```text
orion [OPTIONS] COMMAND [ARGS]...
```

Global options: `--workspace/-C`, `--model/-m`, `--auto/-y`, `--no-tui`,
`--version/-V`.

| Command | Description |
| --- | --- |
| `orion run [PROMPT]` | Run one task headlessly (`--mode`, `--dry-run`, `--json`, `--verbose`, `--no-index`). |
| `orion plan [PROMPT]` | Read-only planning run. |
| `orion build [PROMPT]` | Build run that may edit files and run tests. |
| `orion index [PATHS...]` | Build/refresh the code index (`--force`, `--embeddings local`, `--json`). |
| `orion search QUERY` | Hybrid search (`--limit/-k`, `--embeddings`, `--json`). |
| `orion status` | Show configuration, index, and session status (`--json`). |
| `orion doctor` | Check environment, dependencies, credentials, and index (`--skip-ping`). |
| `orion init` | Create a starter `.env` and `.orionignore` (`--force`). |
| `orion tui` | Open the interactive UI (`--mode`). |
| `orion graph` | Print the agent graph as a Mermaid diagram. |
| `orion serve` | Run the HTTP API (`--host`, `--port`; requires `[server]`). |
| `orion config show` / `set` / `path` | Inspect or update configuration. |
| `orion sessions list` / `show` | Inspect saved sessions. |
| `orion version` | Print the version. |

Examples:

```bash
orion build "add retries to the HTTP client" --dry-run
orion index --embeddings local          # offline embedder, no API key
orion search "where is the database configured" -k 5
orion run "summarise the architecture" --json > summary.json
orion config set ORION_MODEL recursive/flint-v1.0:free
orion doctor
```

---

## Library usage

```python
from orion import Orion, OrionConfig

orion = Orion(OrionConfig.load())

result = orion.run("Add a /health endpoint", mode="build")
print(result.final)
print(result.changes)

# Stream structured events instead of waiting for completion.
for event in orion.stream("Explain the auth flow", mode="plan"):
    print(event["type"], event.get("message", ""))
```

`RunResult` exposes `task`, `mode`, `final`, `plan`, `plan_text`, `changes`,
`review`, `tests`, `usage`, `session_id`, `duration`, `cancelled`, `error`, and
`context`. See [docs/library.md](docs/library.md) and
[docs/events.md](docs/events.md).

---

## HTTP API

Install the extra and start the server:

```bash
pip install "orion-ai[server]"
orion serve --host 0.0.0.0 --port 8765
```

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness and basic configuration. |
| `GET` | `/status` | Config + index status. |
| `GET` | `/config` | Effective configuration (secrets masked). |
| `POST` | `/run` | Run a task and return the result. |
| `POST` | `/stream` | Server-Sent Events for a run. |
| `POST` | `/index` | Build/refresh the index. |
| `GET` | `/search?q=...&k=8` | Hybrid code search. |

---

## Docker

```bash
cp .env.example .env
docker build -t orion-ai:1.0.7 .
docker compose run --rm orion                 # TUI
docker compose run --rm orion run "add tests" # headless
docker compose --profile api up api           # API on :8765
```

The project is mounted at `/workspace`; state lives in `/workspace/.orion`.
See [docs/docker.md](docs/docker.md).

---

## Running everything

This repository contains the Orion tool itself plus a few projects used to test
it. Each part is started separately.

### 1. Orion (TUI / CLI)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,server]"
cp .env.example .env                    # Windows: copy .env.example .env
# edit .env: ORION_LLM_PROVIDER=openrouter and OPENROUTER_API_KEY=<your key>
orion doctor                            # verifies dependencies, key, workspace
orion                                   # interactive TUI in the current directory
```

Orion works in the directory you launch it from, so `cd` into the project you
want it to change first, or pass `-C <path>`.

### 2. Orion backend (HTTP API)

The backend is the FastAPI server in `src/orion/server/app.py`. It wraps the
same engine used by the CLI and TUI.

```bash
pip install -e ".[server]"              # fastapi + uvicorn
orion serve --host 127.0.0.1 --port 8765
```

- Interactive API docs: http://127.0.0.1:8765/docs
- Health check: `curl http://127.0.0.1:8765/health`
- Run a task:

  ```bash
  curl -X POST http://127.0.0.1:8765/run \
    -H "Content-Type: application/json" \
    -d '{"task": "explain the architecture", "mode": "plan"}'
  ```

- Stream events (Server-Sent Events): `POST /stream` with the same body.

The server runs tasks one at a time (a lock serialises runs) and uses the
workspace and `.env` of the directory it was started in. With Docker:
`docker compose --profile api up api`.

### 3. Tests and lint

```bash
make test        # or: python -m pytest
make lint        # ruff check src tests
```

The tests run offline using a fake model, so no API key is needed.

### 4. Sample projects

These were generated or used to smoke-test Orion. They are independent of
Orion and have their own dependencies.

| Folder | What it is | How to run |
| --- | --- | --- |
| `website-test/` | Task Manager: FastAPI + SQLite backend, React + Vite frontend. | Backend: `cd website-test`, `pip install -r backend/requirements.txt`, `uvicorn backend.main:app --reload --port 8000` (docs at http://localhost:8000/docs). Frontend: `cd website-test/frontend`, `npm install`, `npm run dev` (http://localhost:5173). Tests: `python -m pytest backend/test_main.py -q`. See [website-test/README.md](website-test/README.md). |
| `game-test/` | Number-guessing CLI game. | `cd game-test`, `python game.py`; tests with `pytest`. See [game-test/README.md](game-test/README.md). |
| `samples/college-hackathon-3d/` | Three.js landing page with a Flask backend. | `cd samples/college-hackathon-3d`, `pip install -r requirements.txt`, `python server.py`, open http://localhost:8000. See its [README](samples/college-hackathon-3d/README.md). |

Run only one backend on a given port. The Task Manager and the hackathon site
both default to port 8000, so pass `--port` (for example `--port 8011`) or stop
one first. If you change the API port, set `VITE_API_URL` in
`website-test/frontend/.env` to match.

### 5. The top-level `backend/` folder

`backend/` is an unfinished scaffold, not a runnable service. `main.py` only
prints a greeting, and `database/connect.py` is a PostgreSQL helper that needs
`AIVEN_PGHOST`, `AIVEN_PGPORT`, `AIVEN_PGDATABASE`, `AIVEN_PGUSER` and
`AIVEN_PGPASSWORD` in the environment and an existing `users_` table. It needs
Python 3.12 or newer:

```bash
cd backend
pip install -r requirements.txt
python main.py
```

Use the Orion server (section 2) as the backend for Orion itself.

### Troubleshooting

| Symptom | Fix |
| --- | --- |
| `orion: command not found` | Activate the virtualenv, or run `python -m orion`. |
| 401 / 403 from OpenRouter | Check `OPENROUTER_API_KEY` in `.env`. |
| 429 / rate limited | Free models allow about 20 requests per minute and 50 per day. Wait and retry, or use plan mode, which makes fewer calls. |
| `Address already in use` | Pick another `--port`, or stop the process using it. |
| Anything else | Run `orion doctor`. |

---

## Architecture

```text
task ──▶ context ──▶ summarizer ──▶ architect ──▶ finalize ──▶ result   (plan mode)

task ──▶ context ──▶ summarizer ──▶ architect ──▶ generator ──▶ reviewer
                                                     │
                                                     ▼
                                                  evaluator ──▶ finalize ──▶ result
                                                     │
                                                     ▼ (needs changes)
                                                   debugger ──▶ generator
```

- **context** retrieves RAG chunks and a repository overview.
- **summarizer** compresses the context into a short briefing for the architect.
- **architect** (principal architect) produces a structured plan or markdown plan.
- **generator** runs the tool loop: read, search, write, edit, run commands.
- **reviewer** returns a verdict plus issues and suggestions.
- **evaluator** runs real test/lint/type-check commands and combines those signals
  with an independent model verdict. Failed checks always block approval.
- **debugger** turns failed evaluation/review findings into concrete fix notes.
- **finalize** assembles the final report.

### Models used (OpenRouter free tier)

Orion currently runs on **free models served through OpenRouter**
(`ORION_LLM_PROVIDER=openrouter`, base URL `https://openrouter.ai/api/v1`).
Every model below carries the `:free` suffix, so no paid usage is involved.
Each agent role runs on its own model and can be overridden with
`ORION_<ROLE>_MODEL`.

| Pipeline node | Role | Model (OpenRouter) | Env variable |
| --- | --- | --- | --- |
| `context` | Retrieval (RAG) embeddings | `local-hash-v1` (offline hashing embedder, no model call) | `ORION_EMBEDDINGS=local` |
| `summarizer` | Context summarization | `nvidia/nemotron-3.5-lightning:free` | `ORION_SUMMARIZER_MODEL` |
| `architect` | Principal architect (analysis, planning) | `nvidia/nemotron-3-ultra-550b-a55b:free` | `ORION_ARCHITECT_MODEL` |
| `generator` | Task decomposition and code generation | `recursive/flint-v1.0:free` | `ORION_GENERATOR_MODEL` |
| `reviewer` | Code reviewer | `google/gemma-4-26b-a4b-it:free` | `ORION_REVIEWER_MODEL` |
| `evaluator` | Code evaluator | `nvidia/nemotron-3-ultra-550b-a55b:free` | `ORION_EVALUATOR_MODEL` |
| `debugger` | Debugging agent | `recursive/flint-v1.0:free` | `ORION_DEBUGGING_MODEL` |
| `finalize` | Final report | none (assembled from state, no LLM call) | — |
| any role without an override | Fallback model | `recursive/flint-v1.0:free` | `ORION_MODEL` |

Example `.env`:

```dotenv
ORION_LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=<your OpenRouter key>
ORION_MODEL=recursive/flint-v1.0:free
ORION_ARCHITECT_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
ORION_GENERATOR_MODEL=recursive/flint-v1.0:free
ORION_EVALUATOR_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
ORION_REVIEWER_MODEL=google/gemma-4-26b-a4b-it:free
ORION_DEBUGGING_MODEL=recursive/flint-v1.0:free
ORION_SUMMARIZER_MODEL=nvidia/nemotron-3.5-lightning:free
ORION_EMBEDDINGS=local
```

> Free-tier models are rate limited by OpenRouter. When a request is throttled
> Orion retries a bounded number of times and then reports the rate limit.

Tool access is mode-aware:

| Plan mode (read-only) | Build mode (all of the above, plus) |
| --- | --- |
| `read_file`, `list_dir`, `glob`, `grep`, `search_code`, `git_status`, `git_diff` | `write_file`, `edit_file`, `delete_file`, `move_file`, `run_command`, `run_tests` |

More detail in [docs/architecture.md](docs/architecture.md).

---

## Configuration

Configuration is read from `ORION_*` environment variables and layered `.env`
files (home `~/.orion/.env`, then ancestors of the workspace, nearest last).
The most useful settings:

| Variable | Value | Meaning |
| --- | --- | --- |
| `ORION_LLM_PROVIDER` | `openrouter` | LLM backend. OpenRouter free-tier models; `local` (Ollama) is also supported. |
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key (keep it in `.env`, never commit it). |
| `ORION_ARCHITECT_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Principal architect: repository analysis, architecture, initial plan. |
| `ORION_GENERATOR_MODEL` | `recursive/flint-v1.0:free` | Task decomposition and code generation. |
| `ORION_EVALUATOR_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | Code evaluator (uses real verification signals). |
| `ORION_REVIEWER_MODEL` | `google/gemma-4-26b-a4b-it:free` | Code reviewer. |
| `ORION_DEBUGGING_MODEL` | `recursive/flint-v1.0:free` | Debugging agent. |
| `ORION_SUMMARIZER_MODEL` | `nvidia/nemotron-3.5-lightning:free` | Context summarization. |
| `ORION_MODEL` | `recursive/flint-v1.0:free` | Fallback model for roles without an override. |
| `ORION_PLANNER_MODEL` / `ORION_CODER_MODEL` | unset | Legacy per-agent overrides (still honored as aliases). |
| `ORION_MODE` | `build` | `build` or `plan`. |
| `ORION_APPROVAL` | `ask` | `ask`, `auto`, or `deny`. |
| `ORION_EMBEDDINGS` | `local` | Offline hashing embedder (no API call). |
| `ORION_TOP_K` | `8` | Retrieved chunks per run. |
| `ORION_AUTO_INDEX` | `true` | Index automatically before a run. |
| `ORION_DRY_RUN` | `false` | Never write files. |
| `ORION_DATA_DIR` | `<workspace>/.orion` | Sessions, index, and manifests. |

Full list: [docs/configuration.md](docs/configuration.md).

---

## Development

```bash
make install     # pip install -e ".[dev,server]"
make test        # pytest
make lint        # ruff check src tests
make fmt         # ruff format + autofix
make build       # python -m build → dist/
make docker      # docker build -t orion-ai:1.0.7 .
```

The test suite runs without network access: agent orchestration is exercised
with a deterministic fake model, and RAG tests use the local hashing embedder.

---

## Security

- Orion only reads and writes inside the configured workspace; paths that
  escape it are rejected.
- Shell commands are gated by the approval policy and a dangerous-command
  blocklist. Use `--dry-run` or `ORION_APPROVAL=deny` in untrusted settings.
- `.env` files and `.orion/` are excluded from git and from the Docker context.
- **Never commit real API keys.** Rotate any key that has been shared or
  exposed.

---

## License

MIT — see [LICENSE](LICENSE).
