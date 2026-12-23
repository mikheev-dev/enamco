# Project

Expense report processing agent (time-boxed interview challenge, see `README.md`).
It scans `drop-zone/` for CSV files, uses Claude to clean and normalize each expense,
submits every expense individually to the validation API, and writes a Markdown report
per file to `output/` (`<input-filename>-report.md`, format in the README).
Production-ready quality is expected: clear separation of concerns, real error
handling, meaningful tests. Favor simple, readable code over cleverness.

# Commands

Agent code lives in `agent/` (Python, uv project; run uv commands from `agent/`).

- Install: `cd agent && uv sync`
- Test: `cd agent && uv run pytest -q`
- Lint/format: `cd agent && uv run ruff check . --fix && uv run ruff format .`
- API server: `docker compose up api-server` (health: `GET http://localhost:8080/api/health`)
- Full run: `docker compose up` (needs `agent/Dockerfile`)
- Try a sample: `cp sample-data/simple-report.csv drop-zone/`
  (`simple-report` clean, `mixed-report` invalid data, `messy-report` needs Claude to normalize)

# Structure

- `agent/` — our solution: package, tests and the required `Dockerfile`
- `api-server/` — provided validation API (Go). **Read-only: never modify it.**
- `sample-data/` — provided CSV inputs; don't edit
- `drop-zone/` — input CSVs, mounted at `/app/drop-zone` in the container
- `output/` — generated reports, mounted at `/app/output`
- `docker-compose.yml`, `.env.example` — provided; change only if the README requires it
- Container env: `ANTHROPIC_API_KEY`, `API_SERVER_URL` (`http://api-server:8080`)

# Challenge rules

- Must use Claude (Anthropic API) as the AI backbone of the agent
- Must call the validation API for every expense; never re-implement validation rules locally
- Fetch allowed categories from `GET /api/categories` instead of hardcoding them
- Submit expenses one at a time to `POST /api/expenses/validate`; report all returned reasons
- Must produce Markdown reports in `output/` and run via `docker compose up`
- Reports must reflect API results accurately: never "fix" a rejection by guessing data
  (e.g. do not invent an invoice reference)

# Conventions

- Python 3.14 (in `agent/`), type hints everywhere, dataclasses/pydantic for data
- Small functions; explicit error handling, no bare `except`
- No leading underscore on ordinary functions (module-level helpers, test helpers):
  name them `format_links`, not `_format_links`. A leading `_` reads as
  protected/private; use it only for class internals that callers must not touch.
- Log with `logging`, not print
- LLM and validation-API calls each go through one thin wrapper module (easy to mock in tests)
- Keep I/O at the edges; keep business logic pure and testable

# Workflow

- Before coding: propose a short plan and wait for approval
- If requirements are unclear, ask — don't guess
- Work in small steps; write or update tests with each change
- Run tests and lint after every change and report the results
- Before saying "done": run `/design-review` on the diff and summarize what it found
- Finish with a short summary: what works, what is missing, what I would do next

# Plans

- Design plans live in `plans/<feature>/` (git-ignored, local only):
  `README.md` (goal, decisions, libraries, module map, phase table with status,
  verification) plus one `phase-N-<name>.md` per phase (why, steps as a checklist,
  done-when, "Outcome / deviations").
- New feature or larger change: write the plan there first, split into phases,
  and wait for approval before coding. A plan approved in plan mode is copied
  into `plans/<feature>/` before the first phase starts.
- Each phase is sized to be implemented in its own session, to save tokens.
- When asked to implement a phase: read `AGENTS.md`, the feature `README.md` and
  that phase file; read code only where the phase needs it.
- Status in the phase table: `todo`, `in progress`, `done`, or `blocked`/`awaiting <what>`
  (e.g. `awaiting e2e run` when a check needs me). Keep it current as you go.
- When a phase is done: tick its checklist, write a short "Outcome / deviations"
  note (what differs from the plan and why, bugs found, open items), and update
  the status in the feature `README.md`.
- After every phase: STOP and report (what changed, test/lint results, what the next
  phase does). Start the next phase only when I say so.
- Plan changes mid-way (new requirement, review finding, redesign): update the plan
  files first — add or renumber phases, fix the module map — then code.
- Review findings to fix go into the current phase file as a checklist, one item each;
  fix them one at a time, stopping after each.

# Libraries over custom code

- Before writing non-trivial generic logic (retry/backoff, parsing, validation,
  date handling, HTTP clients, rate limiting, caching, CLI args, config loading,
  diffing, text chunking), check whether the standard library or a well-maintained
  library already solves it. Prefer that over a custom implementation.
- Custom code is fine when:
  - the library would force a different architecture or project style
  - the library is heavy (large dependency tree, slow install, big runtime cost)
    compared with the size of the problem (a 10-line helper does not need a framework)
  - the library is unmaintained, badly licensed, or has security concerns
- Always SAY which way you went, in one line of your reply, e.g.
  "Using `tenacity` for retries instead of a custom loop" or
  "Writing this by hand: 8 lines, `<lib>` would be overkill".
- Standard library and dependencies already in the project need no approval.
- A NEW dependency: propose it (name, why, size/maintenance) and wait for my OK.

# Design principles

- Avoid duplicated business rules; extract only when copies must change together
  (rule of three for simple code)
- One reason to change per function/class; do not mix I/O with decisions
- Apply SOLID only where it has a visible payoff here; no interfaces, factories or
  layers for a single implementation
- Prefer boring, explicit code a new teammate can follow in one read
- Group logically related functions into a class instead of a long flat list of
  module-level functions: when several functions share state, config or one
  purpose (e.g. an `Agent` with `run` and its step helpers), make them methods of one
  class. Keep a lone, independent helper module-level; don't create a class for a
  single function.

# Guardrails

- Never read or print secrets from `.env`; never commit it or the API key
- Never modify `api-server/`
- Never delete or weaken tests to make them pass
- Don't make large changes silently; keep diffs small and explain them
