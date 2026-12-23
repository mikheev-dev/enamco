# Expense report agent

Watches `drop-zone/` for CSV files, cleans each expense with Claude, sends every expense to the
validation API and writes `output/<name>-report.md`.

## Run

Put `ANTHROPIC_API_KEY` into `.env` in the repository root (see `.env.example`).

With Docker, from the repository root:

```bash
docker compose up --build
cp sample-data/simple-report.csv drop-zone/
```

Locally, with the API server running (`docker compose up api-server`), from `agent/`:

```bash
uv sync
uv run python -m expense_agent                      # watch ../drop-zone, write to ../output
uv run python -m expense_agent ../sample-data/messy-report.csv --output-dir ../output
```

| Setting | Default | In Docker |
|---------|---------|-----------|
| `ANTHROPIC_API_KEY` | required | from `.env` |
| `API_SERVER_URL` | `http://localhost:8080` | set by compose |
| `DROP_ZONE_DIR`, `OUTPUT_DIR` | `../drop-zone`, `../output` | set in the Dockerfile |
| `LOOP_MODEL`, `NORMALIZER_MODEL` | `claude-haiku-5-5` | defaults (compose passes neither) |

## Test and evaluate

```bash
uv run pytest -q                  # unit tests, no network
uv run ruff check . && uv run ruff format --check .
uv run pytest -m integration      # needs the API server
uv run pytest -m e2e -s -rs       # needs the API server and the key; costs tokens
```

The evaluation in `tests/e2e/` runs the three samples and synthetic files (dates, amounts,
categories, prompt injection, a file of several batches) with the real Claude and API, and prints
the accuracy of status, date, amount, category and reasons, and the tokens used, per file.
The expectations are worked out by hand from the rules; see `test_evaluation.py` for the format.

## Architecture

```
listener (poll) -> per file: ExpenseAgent (reads the allowed categories once)
                     per batch of 20 rows (fresh history, at most 10 turns):
                       Claude picks one tool -> guardrail -> tool changes the batch -> counts returned
                         normalize_batch -> Normalizer (a separate Claude call)
                         validate_batch  -> ValidationClient (one POST per expense)
                         next_batch      -> rows move to the report, next rows are read
                -> report written atomically
```

| Module (`src/expense_agent/`) | Job |
|--------|-----|
| `listener.py` | Poll, choose files, save reports |
| `agent.py`, `tools.py`, `state.py` | The ReAct loop, its three tools and the row statuses |
| `normalizer.py`, `guardrails.py` | Clean dates, amounts and categories, with checks on every answer |
| `llm_client.py`, `validation_client.py` | The only places that call Claude and the API |
| `csv_reader.py`, `report.py` | Stream rows in; render Markdown |

## Key decisions

- A plain async ReAct loop, no framework. The order of the steps is enforced in code.
- The model that chooses tools sees only counts per status, never a path, row or description.
  Its prompt names no tools; names and usage live in the tool definitions.
- The normalizer sees only date, amount and category. Its answer is used only for fields that need
  cleaning, and only if code can trace it to the source: same digits, sign and decimal point; the
  same day, month and year; an allowed category or the original one.
- Dates where both parts could be a month are read day first (`03/04/2025` is 3 April), and a
  two-digit year is 20YY. In amounts, a single `.` is the decimal point, a single `,` before three
  digits separates thousands, and with both the last one is the decimal point.
- No guessing and no local validation rules: unreadable values go to the API as they are, or are
  left out, and the API's reasons are reported.
- **Exception to "submit every expense":** a row whose date, amount or category is longer than 30
  characters is marked `Suspicious`, as a possible prompt injection. It is listed in the report but
  sent neither to Claude nor to the validation API. A `Failed` row (for example, Claude's answer
  failed the checks three times) is not sent to the API either, or got no answer from it.
- A file is processed when it has no report or is newer than its report, once its size and time are
  the same in two polls. A file that fails is tried 3 times, then left until it changes or the
  service restarts. If it changes while processed, the result is discarded.

## Known limitations

- An updated CSV that keeps a modification time older than its report is not noticed
  (for example `cp -p` of an older file).
- Files whose names differ only in the extension's case share one report name.
- If the API stops answering validation requests in the middle of a file, the affected rows are
  reported as `Failed` and the file is not retried; delete its report to run it again.
- Rows are streamed, but the finished report is held in memory. Files are processed one at a time.
- `docker-compose.yml` does not pass `LOOP_MODEL` and `NORMALIZER_MODEL` to the container.
- Injections of 30 characters or less reach the normalizer. The checks limit what an answer can do,
  but cannot rule out that the model follows one: an allowed category, or a number or date that
  really is in the text, would pass.
- Month names are not checked in code; only the day and year of such a date are.
- One replica only: two agents on one drop zone would both process each file.
