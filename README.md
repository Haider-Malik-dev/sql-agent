# sql-agent

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

Ask a question about a SQLite database in plain English and get back an answer with the
numbers and the SQL that produced them. Claude explores the schema through tool calls,
writes read-only SQL, reads any errors that come back, fixes its query and tries again.

```
$ sqlagent ask "Which 5 customers spent the most in 2025?"
```

It ships with a seeded e-commerce database (customers, products, orders, returns) so it
runs end to end without any setup beyond an API key.

## How it works

The agent loop lives in [`agent.py`](src/sqlagent/agent.py) and is written directly on
the Messages API:

```mermaid
flowchart TD
    Q[question] --> H[append to message history]
    H --> M["Claude (Messages API)"]
    M -->|stop_reason = tool_use| T[run every tool_use block]
    T --> G{"run_sql?"}
    G -->|yes| S[sqlglot guard: one SELECT only]
    S --> D[(SQLite, mode=ro,<br/>row cap + timeout)]
    G -->|no| D
    D -->|rows or is_error| R[all tool_results in one user message]
    R --> H
    M -->|pause_turn| H
    M -->|end_turn| A[answer + SQL + trace]
    M -->|refusal / max_tokens / step cap| X[stop with status]
    A --> J[(traces/runs.jsonl)]
    X --> J
```

Three tools are exposed, all with `strict: true` schemas:

| Tool | What it returns |
|---|---|
| `list_tables` | table names |
| `describe_table(table_name)` | columns and types, foreign keys, 3 sample rows |
| `run_sql(query)` | up to 200 rows as JSON, plus a note if the result was truncated |

| Module | Responsibility |
|---|---|
| `llm.py` | the only code that calls the Anthropic SDK; maps SDK exceptions to one `LLMError` |
| `agent.py` | the loop, stop-reason handling, per-step trace |
| `tools.py` | tool schemas and dispatch; tool failures become `is_error` results |
| `db.py` | read-only SQLite connection, row cap, query timeout |
| `guard.py` | sqlglot-based check that a query is a single SELECT |
| `trace.py` | Pydantic models for the run record, JSONL writer |
| `cli.py`, `api.py` | `sqlagent` command and FastAPI app |
| `seed.py` | deterministic sample database |

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cp .env.example .env               # then set ANTHROPIC_API_KEY
sqlagent seed                      # writes data/shop.db
sqlagent ask "Which 5 customers spent the most in 2025?"
```

`python scripts/seed_db.py` builds the same database without installing the package.

## Usage

### CLI

```bash
sqlagent ask "What was the return rate by category in 2025?"
sqlagent ask "Monthly revenue for 2024" --json > run.json   # full result, trace included
sqlagent chat                                                # follow-up questions keep context
sqlagent --db path/to/other.db ask "How many rows are in each table?"
sqlagent --max-steps 6 ask "..."
```

Each tool call is printed as it happens, then the answer, the SQL and a usage summary.
The shape of a run looks like this (illustrative, not captured output):

```
 1 list_tables   6 rows  1 ms
 2 describe_table customers  3 rows  2 ms
 2 describe_table orders  3 rows  1 ms
 2 describe_table order_items  3 rows  1 ms
 3 run_sql SELECT c.id, SUM(o.total) FROM customers c JOIN orders o ...  Error: no such column: o.total  20 ms
 4 run_sql SELECT c.first_name || ' ' || c.last_name AS customer, ...  5 rows  9 ms
+------------------------------ answered ------------------------------+
| <answer naming the five customers and their 2025 spend>             |
+---------------------------------------------------------------------+
SQL
SELECT c.first_name || ' ' || c.last_name AS customer, ...
5 steps, <n> input / <n> output tokens (<n> cached), <t>s, model claude-opus-5-5
```

Step 2 shows Claude asking for several tools in one turn; step 3 shows a failed query
going back as an error and being fixed on the next step.

### HTTP API

```bash
uvicorn sqlagent.api:app --reload

curl localhost:8000/health
curl -X POST localhost:8000/ask \
  -H "content-type: application/json" \
  -d '{"question": "Which category had the most returns in 2025?"}'
```

`POST /ask` returns the same record that goes to the trace log: `answer`, `status`,
`sql` (every successful query, in order), `trace` (one entry per model call with its tool
calls), `usage`, `model` and timing. Statuses other than `answered` (`max_steps`,
`max_tokens`, `refusal`) still return 200 with the reason in `error`. A failed call to the
Anthropic API returns 502; a missing database or missing credentials returns 503.

### Docker

```bash
docker build -t sql-agent .
docker run --rm -p 8000:8000 --env-file .env sql-agent
```

The image seeds the demo database at build time. Mount another SQLite file over
`/app/data/shop.db` to query your own data.

### Configuration

All settings are environment variables (see `.env.example`): `LLM_MODEL` (default
`claude-opus-5-5`), `LLM_EFFORT` (default `medium`), `SQLAGENT_DB`, `SQLAGENT_MAX_STEPS`
(12), `SQLAGENT_MAX_ROWS` (200), `SQLAGENT_QUERY_TIMEOUT` (5 seconds) and
`SQLAGENT_TRACE_FILE` (`traces/runs.jsonl`; empty disables it).

## The sample database

`sqlagent seed` builds it from a fixed random seed with no external data or faker
dependency, so every run produces the same rows:

| Table | Rows |
|---|---|
| customers | 500 |
| categories | 8 |
| products | 123 |
| orders | 3,000 |
| order_items | 5,641 |
| returns | 269 |

Orders span January 2024 to June 2026, with a bump in November and December. A handful
of customers buy far more than the rest, and `order_items.unit_price` drifts from
`products.price`, so revenue questions need the right join rather than a shortcut.

## Safety

The model writes the SQL, so every query is treated as untrusted:

1. **Read-only connection.** The database is opened with `file:...?mode=ro`. SQLite
   itself rejects writes, whatever the query says.
2. **Statement guard.** `sqlglot` parses the query; anything other than exactly one
   `SELECT` (CTEs and `UNION` allowed) is rejected before it reaches SQLite. That covers
   `INSERT`/`UPDATE`/`DELETE`/`DROP`, `ATTACH`, `PRAGMA` and stacked statements.
3. **Row cap.** At most 200 rows go back to the model, with an explicit note when the
   result was cut, so it aggregates in SQL instead of paging through raw rows.
4. **Timeout.** A SQLite progress handler aborts any query that runs past 5 seconds.
5. **Step cap.** The loop stops after 12 model calls per question.

Rejected or failed queries go back to Claude as `is_error` tool results, so a blocked
query is something the model can correct, not a crash.

## Design decisions

**A hand-written loop instead of an agent framework.** The SDK has a tool runner and
there are plenty of agent frameworks, but the loop is the part worth controlling here.
Writing it directly on the Messages API keeps the step cap, the per-step trace, the
safety checks between "model asked for X" and "X ran", and the handling of each
`stop_reason` in one readable function. The cost is that features a framework gives for
free (streaming, retries around tools, compaction) would have to be added by hand.

**Read-only at the connection level, not only in the prompt.** The system prompt says the
database is read-only, but a prompt is a request, not a guarantee: the model can make a
mistake, and data inside the database (a product name, a review) can contain text that
tries to steer it. `mode=ro` makes writes impossible regardless of what the model
produces. The sqlglot guard sits in front of it for two reasons: it gives the model a
clear error message to recover from, and it blocks statements that aren't writes but
are still out of scope, like `ATTACH` and `PRAGMA`. Neither layer depends on the other
being correct.

**Schema discovery through tools.** The schema could go straight into the system prompt,
which for six tables would be cheaper and faster. Tools were chosen because they scale
to databases whose schema won't fit in a prompt, and because `describe_table` returns
sample rows, which tell the model things column types don't (date formats, status
values). On a small database this costs a few extra steps per question.

**Errors are data.** Bad SQL, unknown tables and guard rejections all come back as tool
results with `is_error: true` rather than exceptions. Only failures the model can't fix
(the API being down, auth errors) end the run.

**Strict tools, `auto` tool choice.** Claude Opus 5.5 rejects forced tool choice, so the
system prompt does the steering and `strict: true` guarantees tool inputs match the
schema. Inputs are still validated with Pydantic, which costs nothing and keeps the
toolbox safe to reuse.

**Every stop reason is handled.** `tool_use` runs the tools; `pause_turn` re-sends the
history unchanged; `end_turn` returns the answer; `max_tokens` and `refusal` stop with a
status and the reason (refusals include `stop_details`). Anything else, such as
`model_context_window_exceeded`, ends the run with an `error` status instead of looping. Requests opt into server-side
refusal fallback, and each step records the model that actually served it, so a fallback
shows up in the trace.

**Full assistant content goes back into history.** The loop appends `response.content` as
returned, not just the text, so thinking and fallback blocks are passed back unchanged.
If a run ends without an answer, that exchange is dropped from the chat history so a
dangling `tool_use` can't break the next question.

**One JSON line per run.** Traces go to `traces/runs.jsonl` with the question, status,
every step's stop reason, model, latency and token counts, and every tool call's input,
duration, row count and error. That is enough to answer "why did this take 9 steps?" with
`jq`, without adding a tracing service.

**Sync code.** SQLite access is synchronous and a question is a sequential chain of
calls, so the agent is plain sync Python. FastAPI runs the sync endpoint in its thread
pool, and each request gets its own connection and agent.

## Limitations and next steps

- **No evaluation set yet.** The tests check the loop's mechanics with a scripted fake
  client, not answer quality. The next step is a set of questions with known-correct SQL
  results, scored on whether the agent's numbers match.
- **SQLite only.** Postgres support would mean a read-only role and `statement_timeout`
  in place of `mode=ro` and the progress handler.
- **Tool output is capped by rows, not size.** A wide table with long text columns could
  still send a large payload to the model.
- **Chat history grows without bound.** Long `chat` sessions would need compaction or
  trimming of old tool results.
- **No streaming.** The CLI shows tool calls as they happen but the final answer arrives
  in one piece.
- **The API has no auth or rate limiting.** It is meant to run locally or behind
  something that provides both.

## Development

```bash
pytest
ruff check .
ruff format --check .
```

The tests never call the API: `tests/fakes.py` replays scripted responses built from the
SDK's own response models, which lets the loop be tested through tool calls, a failing
query, its correction and a final answer, as well as the step cap, refusals,
`pause_turn` and API errors.

## License

MIT
