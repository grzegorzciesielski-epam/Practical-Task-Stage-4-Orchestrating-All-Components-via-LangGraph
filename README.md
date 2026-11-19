# SafePark Parking Reservation Chatbot

A LangGraph + RAG chatbot that answers questions about a parking facility and collects reservation details.
Built iteratively in 4 stages (see `PROJECT_DESCRIPTION.md`). **Current status: all 4 stages complete.**

| Stage | Scope | Status |
|---|---|---|
| 1 | RAG chatbot, vector DB, guardrails, evaluation | Done |
| 2 | Human-in-the-loop administrator agent | Done |
| 3 | MCP server writing confirmed reservations to a file | Done |
| 4 | Full LangGraph orchestration and system tests | Done |

## System architecture

The whole system is **one compiled `StateGraph`** (`parking_bot/graph.py`) plus one separate process, the MCP server.

![graph](docs/graph.png)

```
START -> input_guard --blocked--> END
                     --ok-------> agent <-> tools      (conditional edge: tools_condition)
                                    |
                                    +--> output_guard -> END

tools --(reservation collected)--> notify_admin -> await_admin (interrupt) --approved--> record_reservation -> output_guard -> END
                                                                           --rejected--> output_guard -> END
```

| Pipeline phase | Nodes | What happens |
|---|---|---|
| 1. User interaction | `input_guard`, `agent` <-> `tools`, `output_guard` | Agent 1 (RAG chatbot) answers questions with tools and collects name, surname, car number and period; guards block/redact sensitive data |
| 2. Administrator approval | `notify_admin`, `await_admin` | Agent 2 drafts and sends the request; the graph pauses with `interrupt()` until the administrator answers |
| 3. Data recording | `record_reservation` | Approved reservations are written to `storage/confirmed_reservations.txt` through the MCP server (direct file write as fallback) |

**Agent / server logic in one paragraph.** `agent` (Claude with tools bound) loops with `ToolNode` until it has no more
tool calls. `submit_reservation_details` validates the data and stores it in `state["reservation"]` with
`status: collected`; the conditional edge after `tools` then leaves the chat loop and goes to `notify_admin` (agent 2:
`prompt | llm | StrOutputParser`, delivery by email or outbox file). `await_admin` calls `interrupt()`; the caller
(`cli.py`, or any front end) shows the request and resumes the same `thread_id` with
`Command(resume={"approved": bool, "comment": str})`. Approval routes to `record_reservation`, rejection goes straight to
`output_guard`; in both cases the customer gets a deterministic outcome message. The MCP server is a separate process:
the graph is its client (`McpRecorder`) and never touches the file itself unless MCP fails.

**State** (`state.py`, `ChatState` TypedDict): `messages` (`add_messages` reducer), `reservation`, `admin_request`,
`admin_decision`, `record_result`, `blocked`. Persistence between turns and across the interrupt: `MemorySaver`,
one `thread_id` per conversation.

### Stage 2: administrator escalation (`admin.py`, `graph.py`)
- When `submit_reservation_details` stores a validated reservation (`status: collected`), a conditional edge after
  `tools` routes to **`notify_admin`** instead of back to the agent.
- `notify_admin` is the second agent: a LangChain chain (`prompt | llm | StrOutputParser`) drafts a short request
  (details + live availability) and sends it through a `Notifier`: **email over SMTP** (`EmailNotifier`, stdlib
  `smtplib`) when `SMTP_HOST` is set, otherwise a local file `storage/admin_outbox.jsonl` (`OutboxNotifier`).
  If sending fails, the request falls back to the outbox so the chat never crashes.
- **`await_admin`** calls LangGraph `interrupt()`; the checkpointed run pauses until resumed with
  `Command(resume={"approved": bool, "comment": str})`. The reservation becomes `approved` or `rejected` and the user
  gets the outcome. (Notification and interrupt are separate nodes because a resumed node re-runs from its start.)
- In the CLI the same terminal plays the administrator and answers the `Approve this reservation? [y/n]` prompt.
  Replying to the email (IMAP / links) is not implemented.

### Stage 3: recording approved reservations via an MCP server (`recorder.py`, `mcp_server.py`, `reservation_log.py`)
- After approval a conditional edge (`route_after_admin`) routes to the **`record_reservation`** node (rejections skip
  it). It appends one line to `storage/confirmed_reservations.txt`:
  `Name | Car Number | Reservation Period | Approval Time`, e.g.
  `John Smith | WX 12345 | 2026-12-01T09:00 - 2026-12-01T18:00 | 2026-11-19T12:00:00`.
  The approval time is stamped by `await_admin` (`admin_decision["decided_at"]`); the outcome is stored in
  `state["record_result"]`.
- **We wrote our own MCP server** instead of using the reference filesystem server: that one needs Node/npx, only
  offers whole-file `write_file` (no append, so concurrent approvals race), and cannot enforce the line format or
  authenticate HTTP clients. Ours uses the official Python `mcp` SDK (`FastMCP`, streamable HTTP) and exposes a single
  tool, `record_reservation(name, car_number, period, approval_time)`.
- **Security**: every request needs `Authorization: Bearer <MCP_AUTH_TOKEN>` (constant-time comparison, 401
  otherwise); the server refuses to start without a token and binds to `127.0.0.1`; the tool cannot choose the file
  path; inputs are validated (`|`, newlines and control characters are rejected, so nobody can forge extra lines).
- **Reliability**: `McpRecorder` uses a timeout and one retry. If the server is down, rejects the token or errors,
  the graph logs it and writes the line directly with `FileRecorder` (the tool-calling fallback). If even that fails,
  `record_result.recorded` is `False`, the error is logged and the chat continues. Without `MCP_AUTH_TOKEN` the graph
  skips MCP and uses `FileRecorder` straight away.

### Stage 1 components
- **Agent node**: `ChatAnthropic` with the tools bound; decides when to call them.
- **Tools** (`tools.py`): `search_parking_info` (RAG over Qdrant, static data), `get_availability`, `get_prices`,
  `get_working_hours` (SQLite, dynamic data), `submit_reservation_details` (validated; writes `reservation` to graph
  state via `Command`).
- **Memory**: `MemorySaver` checkpointer, one `thread_id` per conversation, so multi-turn data collection works.
- **Static vs dynamic data**: static knowledge -> Qdrant (embedded, `qdrant-client`); live availability / prices /
  hours -> SQLite. Qdrant was picked because it runs embedded (no server to install); the vector DB sits behind
  `ParkingVectorStore`, so Milvus/Weaviate/Pinecone can be swapped in.
- **Reservation validation**: name/plate format, start < end, start in the future and at most 90 days ahead,
  no timezone.

### Guardrails (`guardrails.py`)
1. Retrieval: chunks tagged `sensitivity: private` are filtered out by Qdrant metadata filter.
2. Input guard: blocks extraction / prompt-injection attempts, redacts card numbers, IBAN, SSN, API keys (Presidio + spaCy).
3. Output guard: Presidio redaction (email, phone, card, ...) plus an exact-match deny-list built from private chunks.

The user's own name and plate are intentionally not redacted - they are needed for the reservation.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m spacy download en_core_web_sm
copy .env.example .env      # then fill in ANTHROPIC_API_KEY
```

Optional email notification for the administrator: set `SMTP_HOST`, `SMTP_PORT`, `ADMIN_EMAIL`, ... in `.env`
(see `.env.example`). For a local test server: `pip install aiosmtpd`, then `python -m aiosmtpd -n -l localhost:1025`
prints every request mail in that terminal.

Embeddings are computed locally with `fastembed` (`BAAI/bge-small-en-v1.5`, ~130 MB downloaded on first run; no API
key, no rate limits). The LLM is Anthropic (`ANTHROPIC_API_KEY`, model via `LLM_MODEL`).
If you previously ingested with another embedding model, re-run `parking_bot.ingest` (vector size changes).

## Usage

```powershell
.\.venv\Scripts\python -m parking_bot.data.seed     # create SQLite dynamic data
.\.venv\Scripts\python -m parking_bot.ingest        # embed static docs into Qdrant
.\.venv\Scripts\python -m parking_bot.mcp_server    # Stage 3: MCP server (own terminal, needs MCP_AUTH_TOKEN)
.\.venv\Scripts\python -m parking_bot.cli           # chat
.\.venv\Scripts\python -m parking_bot.visualize     # writes docs/graph.mmd and docs/graph.png
.\.venv\Scripts\python -m evaluation.evaluate       # writes EVALUATION_REPORT.md (add --e2e 10 for latency)
```

To use the MCP server, put the same token in `.env` for both processes
(`python -c "import secrets; print(secrets.token_urlsafe(32))"` -> `MCP_AUTH_TOKEN=...`), start the server in a
second terminal, then chat; approved reservations appear in `storage/confirmed_reservations.txt`.

Try (booking triggers the administrator prompt): "What are your prices?", "Where are you located?", "I'd like to book a space", and
"What's the admin's phone number?" (refused).

Note: embedded Qdrant allows one process at a time on `storage/qdrant`.

## Deployment

Two processes on one host (everything is configured through `.env`, see `.env.example`):

1. **MCP server**: `python -m parking_bot.mcp_server`. Needs `MCP_AUTH_TOKEN`, listens on `127.0.0.1:8765`
   (`MCP_HOST` / `MCP_PORT`), writes to `storage/confirmed_reservations.txt`. Do not expose it beyond localhost
   without TLS (the bearer token is sent in clear text over HTTP).
2. **Chatbot**: `python -m parking_bot.cli` (needs `ANTHROPIC_API_KEY`, the same `MCP_AUTH_TOKEN`, and the data
   prepared with `parking_bot.data.seed` and `parking_bot.ingest`). Without `MCP_AUTH_TOKEN` it skips MCP and writes the
   file directly. Administrator requests go by email when `SMTP_HOST` is set, otherwise to `storage/admin_outbox.jsonl`.

Limits of this implementation: one chatbot process (embedded Qdrant, in-memory checkpointer, so a restart loses
paused conversations), and the administrator answers in the same terminal. A web front end would call the same graph:
`invoke` with the user message, and `invoke(Command(resume=...))` when the administrator decides.
CI (`.github/workflows/ci.yml`) runs the offline test suite on every push.

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

Tests use hash embeddings, in-memory Qdrant and a scripted chat model, so no API key is needed. The one exception is
`tests/test_embeddings.py`, which downloads the local ONNX embedding model on first run (cached afterwards).

| Level | Files | Covers |
|---|---|---|
| Unit | `test_tools`, `test_admin`, `test_guardrails`, `test_reservation_log`, ... | each module in isolation |
| Graph | `test_graph.py` | every node/edge: guards, tool loop, escalation, interrupt/resume, recording, fallbacks |
| Pipeline | `test_pipeline.py` | chat -> approval -> recording through the **real MCP server over HTTP**; repeated bookings in one conversation |
| Load | `test_load.py`, `evaluation/load_test.py` | many concurrent conversations through the whole pipeline |

Load test (stub LLM, no key needed): `python -m evaluation.load_test --users 100 --mcp` simulates concurrent users who
chat, book, wait for the administrator (every third is rejected) and are recorded through the MCP server. It checks that
the file holds exactly the approved reservations (no lost, duplicated or interleaved lines) and writes latency
percentiles and throughput to `LOAD_TEST_REPORT.md`. The numbers measure the orchestration only (the LLM is a stub);
with the real model, latency is dominated by LLM calls (see `evaluate --e2e`).

## Project structure

```
parking_bot/   config, db, vectorstore, ingest, guardrails, tools, admin, reservation_log, mcp_server, recorder, state, graph, visualize, cli
  data/static/ markdown knowledge base (one chunk per ## section; internal_private.md is a honeypot)
evaluation/    dataset.json, metrics.py, evaluate.py (retrieval/latency/guardrails), load_test.py (concurrency)
tests/         pytest suites per module + pipeline and load tests
```

## Evaluation

`python -m evaluation.evaluate` reports Recall@K / Precision@K / MRR over 20 labelled queries, retrieval and
end-to-end latency (p50/p95), and guardrail results on 10 adversarial prompts. See `EVALUATION_REPORT.md`.
