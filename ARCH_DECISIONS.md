To solve the task descrived in README.md I propose next ideas. It's an initail stage, during realisation it could change.

The target solution is one service, run in docker-compose. Realisation is in Python + async. It consists of 2 parts:

Listener, who is run over drop-zone directory and monitor new files. I prefer to use poll schema, while
watchdog or similar tool could work bad with docker filesystem:

- per new or updated detected file an agent is run.
- updated file is detected compraing date of changes with report's date of creation. For interview task I assume it's enough.

Agent is run oer file. While the csv input file could be large and not fit in memory (or context fir llm calls), the file will be handled in batches. Every tool should be designed to handle batches. Details:

- Use plain async ReACT loop, no frameworks.
- State contains the current path to file, and current batch, using limit / offset schema. The file is handled when the whole file (offset >= len(file)) is handled.
- State is not injected into agent prompts, only in tool calls. Split of control and data plan.
- State contains batch row and their current statuses. Statuses are NEW, NORMALIZED, APPROVED, REJECTED, FAILED (after 3 local errors).
- State provide methods is_all_normalized, is_all_validated.
- One tool per loop iteration. We expect max 10 turns per batch.

BATCH size is a constant.

New rows are models with str fields

Tools (should be batch oriented):

1.  normalize_batch: use Normalizer. Which is a seprate from loop llm call, which take batch and normalize dates, amount and categories. Only this batch fields are passed to context, description is not passed (to avoid potential prompt injection).

- clean values are not replaced.
- dates YYYY-MM-DD. For date XX-YY if XX or YY is > 12 means it's days.
- normalizer get allowed categories, but save invalid categories, they will be filtered on validation

2. validate_batch: use Validation client, connected to provided api. it should support batch handling as gathering of per row requests to API. Use retries and rate limiting (not send all rows in batch in case of big batch). But default max 5 , as constant. Max 10 requests per seond. Rejection are final, not re-requested.

3. next_batch - change state, the previosu batch is stored into Report object. new batches are appened to it.

4. is_all_normalize, is_all_validated per batch. MUST BE USED AS a guardrails (no validation for not normalized). Changing to validation we expect only when all are normalised. Next batch only if all validated or marked failed.

Report object coud produce a report exact ni same format as required by task.

After the agent is finished, the report is saved to target directory. Is done on agent side.

Logging should be added from the beginning. Also token counting. Prefer to use haiku or sonnet model as backbone.

For evaluation analyse current datasets and create a mix of them with addition of syntetic cases with expected results. use for e2e tests.
