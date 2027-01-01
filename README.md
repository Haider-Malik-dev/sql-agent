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
    S --> D[(SQLite, mode=ro,<br/>authorizer, limits, timeout)]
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
| `list_tables` | table and view names |
| `describe_table(table_name)` | columns and types, foreign keys, 3 sample rows with email and phone masked; for a view, its columns only |
| `run_sql(query)` | up to 200 rows and 40,000 characters as JSON, plus a note if the result was cut |

| Module | Responsibility |
|---|---|
| `llm.py` | the only code that calls the Anthropic SDK; maps SDK exceptions to one `LLMError` |
| `agent.py` | the loop, stop-reason handling, per-step trace |
| `tools.py` | tool schemas and dispatch; tool failures become `is_error` results |
| `db.py` | read-only SQLite connection, authorizer, size limits, row cap, query timeout |
| `masking.py` | which sample-row columns to mask, and how |
| `evals.py` | question sets, result-set comparison, the eval runner |
| `guard.py` | sqlglot-based check that a query is a single SELECT with nothing risky inside |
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
Seeding again replaces an earlier sample database. Any other file at that path is left alone
unless you pass `sqlagent seed --force`.

## Usage

### CLI

```bash
sqlagent ask "What was the return rate by category in 2025?"
sqlagent ask "Monthly revenue for 2024" --json > run.json   # full result, trace included
sqlagent chat                                                # follow-up questions keep context
sqlagent --db path/to/other.db ask "How many rows are in each table?"
sqlagent --max-steps 6 ask "..."
sqlagent eval                                                # score 20 questions, see below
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

Ctrl+C stops the question, not the chat: the steps so far are printed and logged with the
status `cancelled`, and the next question follows on from the last one that was answered.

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
(12), `SQLAGENT_MAX_ROWS` (200), `SQLAGENT_MAX_RESULT_CHARS` (40,000),
`SQLAGENT_QUERY_TIMEOUT` (5 seconds) and
`SQLAGENT_TRACE_FILE` (`traces/runs.jsonl`; empty disables it). If the trace can't be
written, the answer is still returned and a warning goes to stderr.

`SQLAGENT_SAMPLE_ROWS` (3) sets how many sample rows `describe_table` returns; 0 turns
them off. `SQLAGENT_PII_COLUMNS` (`customers.email,customers.phone`) lists the columns
masked in those rows, as `table.column` or `*.column` for every table; set it empty to
mask nothing. `SQLAGENT_BLOCK_PII=1` also makes `run_sql` refuse any query that reads one of
them, as described [below](#design-decisions). With the defaults, a sample customer comes back as:

```json
{"id": 1, "first_name": "Usman", "last_name": "Dubois", "email": "u***@example.com",
 "phone": "+* *** *** **05", "country": "United States", "city": "Seattle",
 "signup_date": "2024-05-16"}
```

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

Emails use `example.com` and phone numbers use a 555 block, so none of the personal data
is real. Orders span January 2024 to June 2026, with a bump in November and December. A handful
of customers buy far more than the rest, and `order_items.unit_price` drifts from
`products.price`, so revenue questions need the right join rather than a shortcut.

## Evaluation

`sqlagent eval` runs the agent over 20 questions about the sample database and scores
each answer by its result set, not its wording:

```bash
sqlagent eval                                     # all 20 questions
sqlagent eval --only revenue_2025,busiest_month   # a subset, by id
sqlagent eval --out eval.json --min-accuracy 0.8  # JSON report; exit 1 below 80%
sqlagent eval --questions my_set.toml             # your own questions
```

The questions are in [`shop_questions.toml`](src/sqlagent/shop_questions.toml), each
with a reference query, and range from counting customers to average order value and
top-5 spenders. Before any model call, the harness runs every reference query to get the
expected rows. Then, for each question, it starts a fresh agent, takes the last query the
agent ran successfully, runs it again with a 10,000-row cap and compares the results:

- Each expected column has to match a different column of the agent's result, row for
  row. Extra columns, column names and column order don't matter.
- Rows are compared as a multiset unless the question asks for an order
  (`ordered = true`, used once, for "from most to fewest").
- Numbers are rounded to 2 decimal places, or to 2 significant digits below 0.1, so a rate
  of 0.063 doesn't pass for 0.056. Numeric text counts as a number, and text is compared
  without regard to case.
- A run that ends without an answer (step cap, refusal, error), or answers without
  running any SQL, counts as wrong.

Where a question depends on a definition, it states one ("revenue is quantity times unit
price, excluding cancelled orders"), so a miss means a wrong query rather than another
reasonable reading. The tests check that no top-N question has a tie at its cut-off.

Each question prints one line as it finishes, with a reason under any failure, followed
by the totals. The shape (illustrative, not captured output):

```
 1/20 customer_count               pass  <n> steps  <n> in / <n> out  <t>s
 ...
11/20 revenue_2025                 fail  <n> steps  <n> in / <n> out  <t>s
       no column matches expected column 1: expected values like [...], got first row (...)
 ...
accuracy  <correct>/20 (<pct>)
steps     <mean> per question on average
tokens    <n> input / <n> output (<n> cached)
model     claude-opus-5-5
```

`--out` writes the same data as JSON, including the query that was scored for each
question. If the first call for a question gets nothing back from the model (a bad key,
no network), the eval stops there instead of sending the remaining questions.

**No real-model results are published yet.** Running the eval needs an API key, and no
accuracy figure in this repository comes from a model. The harness is tested with a
scripted fake model (`ScriptedSQLModel` in `tests/fakes.py`): answering every question
with its reference query scores 20/20, and wrong, misordered, blocked and missing
queries are scored as failures with the expected reason.

## Safety

The model writes the SQL, so every query is treated as untrusted:

1. **Read-only connection.** The database is opened with `file:...?mode=ro`, so SQLite
   rejects writes to it whatever the query says. Read-only mode has two gaps: `ATTACH`
   still creates the file it names if it is missing, and `VACUUM INTO` writes a full
   copy of the database to any path SQLite can open. Both need an attached-database
   slot, so the connection allows zero.
2. **Statement guard.** `sqlglot` parses the query; anything other than exactly one
   `SELECT` (CTEs and `UNION` allowed) is rejected before it reaches SQLite. That covers
   `INSERT`/`UPDATE`/`DELETE`/`DROP`, `ATTACH`, `PRAGMA` and stacked statements. It also
   refuses `load_extension` and the file functions, `pragma_*` table functions
   (`pragma_database_list` would reveal the database's path on disk), queries over
   20,000 characters, and statement keywords that sqlglot ended up reading as names.
3. **Authorizer.** While a model query runs, a SQLite authorizer callback allows only
   table reads and function calls, minus the functions the guard refuses, plus the
   `data_version` counter that SQLite reads when it searches a full-text (FTS5) table.
   SQLite calls it with what it actually compiled, so it still holds if sqlglot and SQLite
   ever disagree about what a query means.
4. **Size limits.** At most 200 rows and 40,000 characters go back to the model, with an
   explicit note when the result was cut, so it aggregates in SQL instead of paging through
   raw rows. If the first row is too long by itself, its long values are cut instead. No
   string or blob may exceed 1 MB, so `zeroblob(1000000000)` fails instead of allocating
   a gigabyte in one step that the timeout can't interrupt.
5. **Timeout.** A query that runs past 5 seconds is interrupted at its next row. SQLite can't
   stop in the middle of one, so a `LIKE` or `GLOB` pattern may have at most 1,000 characters:
   with SQLite's own limit of 50,000, a single comparison can take minutes.
6. **Step cap.** The loop stops after 12 model calls per question.

What each kind of input runs into. Every row is a test in `tests/test_guard.py` or
`tests/test_db_and_tools.py`; the connection-level layers are also tested with the guard
bypassed.

| Input | Example | Stopped by |
|---|---|---|
| Writes and schema changes | `DELETE FROM orders` | guard, read-only connection, authorizer |
| A write hidden in a CTE | `WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x` | guard (it checks every node, not just the root) |
| A second statement behind a comment | `SELECT 1 /* ; */ ; DELETE FROM orders` | guard; `sqlite3` also runs one statement per call |
| `ATTACH`, `VACUUM INTO` | `VACUUM INTO '/tmp/copy.db'` | guard, attached-database limit of 0, authorizer |
| `ATTACH` inside an expression | `SELECT (ATTACH 'x.db' AS x)` | guard (not valid SQL, so it fails to parse) |
| `PRAGMA`, including in subqueries | `SELECT file FROM pragma_database_list` | guard, authorizer |
| Extension loading, file functions | `SELECT load_extension('x.so')` | guard, authorizer; `sqlite3` also leaves extension loading off |
| A keyword the parser reads as a name | `SELECT 1 --` + newline + `DELETE FROM orders` | guard |
| A blocked column, with `SQLAGENT_BLOCK_PII=1` | `SELECT 1 FROM customers WHERE email LIKE 'a%'` | authorizer |
| Text that can't be parsed | `SELECT 'unterminated`, 3,000 nested brackets | guard (returned as an error, not a crash) |
| Very long queries | a 50,000-value `IN (...)` list | guard (20,000-character limit) |
| Huge values | `SELECT zeroblob(1000000000)` | 1 MB value limit |
| Runaway queries | an unbounded recursive CTE | 5-second timeout |
| A slow comparison | a 400,000-character text `LIKE` a 10,000-character pattern | 1,000-character pattern limit |
| Large results | `SELECT * FROM order_items` | 200-row cap |
| Long text | `SELECT body FROM articles` | 40,000-character cap |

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
tries to steer it. `mode=ro` makes writes to the database impossible regardless of what
the model produces, and the authorizer and the attached-database limit cover what
`mode=ro` leaves open. The sqlglot guard sits in front of them because it can explain
itself: the model gets "The function load_extension() is not allowed" rather than
SQLite's bare "not authorized", which gives it something to correct. Each layer is tested
with the others out of the way, so none of them depends on another being correct.

**Schema discovery through tools.** The schema could go straight into the system prompt,
which for six tables would be cheaper and faster. Tools were chosen because they scale
to databases whose schema won't fit in a prompt, and because `describe_table` returns
sample rows, which tell the model things column types don't (date formats, status
values). On a small database this costs a few extra steps per question.

**Masked samples, unmasked queries.** Sample rows are there to show formats, not people,
so `describe_table` masks the configured columns: an email keeps its first letter and
domain, anything else keeps its punctuation and last two characters. The result lists
the masked columns so the model doesn't take the stars for the data. A view gets no
sample rows, because it can show a masked column under another name. That keeps personal
data out of schema exploration, which happens on nearly every question. `run_sql` is not
masked, because a question like "how many customers use each email domain" needs the real
values.

**Blocking is enforced by SQLite.** When no question may see those columns, set
`SQLAGENT_BLOCK_PII=1`. The authorizer then refuses a query that touches one anywhere: in the
output, in `SELECT *`, in a filter or a sort, or through a view that gives it another name.
It is told which stored column is being read, so there is no SQL text to outsmart. The
model gets the column's name in the error and can leave it out. Counting and joining the same
table still work, but a view that includes such a column can't be used at all. A generated
column that is worked out from a listed one, such as `lower(email)`, is masked and blocked
with it.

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
duration, row count and error. The file is locked for each line, so API requests that
finish together don't damage each other's. That is enough to answer "why did this take 9 steps?" with
`jq`, without adding a tracing service.

**Sync code.** SQLite access is synchronous and a question is a sequential chain of
calls, so the agent is plain sync Python. FastAPI runs the sync endpoint in its thread
pool, and each request gets its own connection and agent.

## Limitations and next steps

- **No real-model eval numbers yet.** The eval harness exists and is tested, but it has
  not been run against the API for this repository.
- **The eval scores the last query, not the answer text.** An agent that runs the right
  query and then misquotes a number in its prose still passes. An answer built from two
  queries is judged on the second, and a final query that returns the whole ranking
  when the question asked for the top one fails. Twenty questions on one synthetic
  database is also a small sample.
- **Masking and blocking go by column name.** Only the columns in `SQLAGENT_PII_COLUMNS` are
  covered. Names aren't in it unless you add them, and neither is a copy of an email in
  another table, a notes field or a full-text index. Without `SQLAGENT_BLOCK_PII`, `run_sql`
  returns whatever the query selects.
- **SQLite only.** Postgres support would mean a read-only role and `statement_timeout`
  in place of `mode=ro`, the authorizer and the timer.
- **Old text encodings are read, not searched.** Text that isn't UTF-8 is taken to be
  Windows-1252, the usual case for a database filled from an old Windows export. SQLite
  still compares the stored bytes, so `WHERE city = 'Málaga'` doesn't find such a row.
- **Values over 1 MB can't be read.** The cap that stops a runaway `zeroblob` also applies
  to stored ones. On text that long even `length()` fails.
- **The timeout works between rows, not inside one.** `instr()` and `replace()` on two values of
  several hundred thousand characters can take tens of seconds, and nothing stops them before
  the row is done.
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
`pause_turn` and API errors. The eval tests use `ScriptedSQLModel` from the same file,
which answers each question with a chosen query, so the scoring is checked end to end
through the real agent loop.

## License

MIT
