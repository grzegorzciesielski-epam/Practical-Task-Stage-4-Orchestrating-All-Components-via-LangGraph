"""Load test of the whole pipeline (chat -> administrator approval -> recording); writes LOAD_TEST_REPORT.md.

    python -m evaluation.load_test --users 50            # recording through the direct file fallback
    python -m evaluation.load_test --users 50 --mcp      # recording through a real MCP server (HTTP + bearer token)

N simulated users chat concurrently (one `thread_id` each), ask a question, book a space, wait at the
administrator interrupt and get approved (every third user is rejected). The LLM is a stateless stub, so the
test needs no API key and measures the orchestration itself: graph, checkpointer, guards, MCP round trip.
"""
import argparse
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from langchain_core.embeddings import FakeEmbeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.types import Command
from qdrant_client import QdrantClient

from evaluation.metrics import mean, percentile
from parking_bot import db
from parking_bot.config import ROOT
from parking_bot.graph import build_graph
from parking_bot.guardrails import SensitiveDataGuard, denylist_from_documents
from parking_bot.mcp_server import build_app
from parking_bot.recorder import FileRecorder, McpRecorder, Recorder
from parking_bot.vectorstore import ParkingVectorStore, load_static_documents

TOKEN = "load-test-token"


class LoadTestLLM(BaseChatModel):
    """Stateless stand-in for the chat model (safe to share between threads, unlike an ordered script)."""

    delay: float = 0.0  # simulated model latency in seconds

    @property
    def _llm_type(self) -> str:
        return "load-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(self.delay)
        last = messages[-1]
        if "writing to the parking administrator" in str(messages[0].content):  # admin agent's prompt
            msg = AIMessage("Please approve or reject this reservation (reply APPROVE or REJECT).")
        elif isinstance(last, HumanMessage) and "book" in str(last.content).lower():
            idx = int(re.search(r"#(\d+)", str(last.content)).group(1))
            day = datetime.now() + timedelta(days=5)
            args = {"first_name": "Load", "surname": "Tester", "car_number": plate(idx),
                    "start": day.replace(hour=9, minute=0, second=0, microsecond=0).isoformat(),
                    "end": day.replace(hour=18, minute=0, second=0, microsecond=0).isoformat()}
            msg = AIMessage(content="", tool_calls=[{"name": "submit_reservation_details", "args": args,
                                                     "id": f"call_{idx}", "type": "tool_call"}])
        else:
            msg = AIMessage("Parking costs 3 EUR per hour.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


class CountingNotifier:
    """Stands in for the administrator's mailbox: remembers every request (list.append is thread-safe)."""

    def __init__(self):
        self.sent: list[str] = []

    def send(self, subject: str, body: str) -> None:
        self.sent.append(subject)


def plate(idx: int) -> str:
    return f"LT {10000 + idx}"


def is_approved(idx: int) -> bool:
    return idx % 3 != 2  # every third user is rejected by the administrator


@contextmanager
def running_mcp_server(path: Path, token: str = TOKEN):
    """Start the real MCP server (uvicorn in a thread) on a free local port; yields its URL."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(build_app(token, path, port=port), host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("MCP server did not start")
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def build_load_graph(recorder: Recorder, workdir: Path, guard: SensitiveDataGuard | None = None,
                     llm_delay: float = 0.0):
    """The real graph with only the model, vector DB, notifier and recorder swapped for offline versions."""
    workdir.mkdir(parents=True, exist_ok=True)
    db.init_db(workdir / "parking.db")
    guard = guard or SensitiveDataGuard(denylist_from_documents(load_static_documents()))
    store = ParkingVectorStore(FakeEmbeddings(size=8), client=QdrantClient(":memory:"))  # never searched here
    notifier = CountingNotifier()
    graph = build_graph(llm=LoadTestLLM(delay=llm_delay), vectorstore=store, guard=guard,
                        db_path=workdir / "parking.db", notifier=notifier, recorder=recorder)
    return graph, notifier


def simulate_user(graph, idx: int) -> dict:
    """One full conversation; returns its timings. Any failed expectation raises."""
    cfg = {"configurable": {"thread_id": f"user-{idx}"}}
    approved = is_approved(idx)

    t0 = time.perf_counter()
    graph.invoke({"messages": [HumanMessage("What are your prices?")]}, cfg)
    t1 = time.perf_counter()
    paused = graph.invoke({"messages": [HumanMessage(f"Please book a space, request #{idx}")]}, cfg)
    t2 = time.perf_counter()
    assert paused.get("__interrupt__"), "reservation was not escalated to the administrator"
    done = graph.invoke(Command(resume={"approved": approved, "comment": "load test"}), cfg)
    t3 = time.perf_counter()

    assert done["reservation"]["status"] == ("approved" if approved else "rejected")
    if approved:
        assert done["record_result"]["recorded"] is True, "approved reservation was not recorded"
    else:
        assert "record_result" not in done
    return {"idx": idx, "approved": approved, "via": (done.get("record_result") or {}).get("via"),
            "chat_s": t1 - t0, "escalation_s": t2 - t1, "approval_s": t3 - t2}


def check_file(path: Path, n_users: int) -> list[str]:
    """Problems found in the confirmed-reservations file (empty list = file is exactly as expected)."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    expected = {plate(i) for i in range(n_users) if is_approved(i)}
    problems = []
    cars = []
    for line in lines:
        parts = line.split(" | ")
        if len(parts) != 4 or parts[0] != "Load Tester":
            problems.append(f"malformed line: {line!r}")
        else:
            cars.append(parts[1])
    if len(cars) != len(set(cars)):
        problems.append("duplicate lines")
    if set(cars) != expected:
        problems.append(f"recorded cars differ from approved users: missing={sorted(expected - set(cars))[:5]} "
                        f"unexpected={sorted(set(cars) - expected)[:5]}")
    return problems


def run_load(graph, notifier: CountingNotifier, path: Path, n_users: int, workers: int = 20) -> dict:
    """Run n_users conversations on a thread pool and verify graph results, notifications and the file."""
    errors, results = [], []

    def one(idx):
        try:
            results.append(simulate_user(graph, idx))
        except Exception as exc:  # collect instead of aborting the whole run
            errors.append(f"user {idx}: {type(exc).__name__}: {exc}")

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, range(n_users)))
    wall = time.perf_counter() - start

    problems = errors + check_file(path, n_users)
    if len(notifier.sent) != n_users - len(errors):
        problems.append(f"{len(notifier.sent)} admin requests sent for {n_users - len(errors)} reservations")
    phases = {name: [r[key] * 1000 for r in results] for name, key in
              [("Chat turn (RAG agent)", "chat_s"), ("Booking -> admin escalation", "escalation_s"),
               ("Admin decision -> recording", "approval_s")]}
    return {"users": n_users, "workers": workers, "wall_s": wall, "throughput": n_users / wall if wall else 0.0,
            "approved": sum(r["approved"] for r in results), "problems": problems,
            "phases": {k: {"p50": percentile(v, 50), "p95": percentile(v, 95), "mean": mean(v)}
                       for k, v in phases.items() if v}}


def render_report(res: dict, mode: str) -> str:
    lines = ["# Load Test Report", "",
             f"_Generated {datetime.now():%Y-%m-%d %H:%M}; recording via **{mode}**; stub LLM (no network)_", "",
             f"- Concurrent users: **{res['users']}** ({res['workers']} worker threads), "
             f"approved: {res['approved']}, rejected: {res['users'] - res['approved']}",
             f"- Wall time: {res['wall_s']:.2f} s, throughput: {res['throughput']:.1f} conversations/s",
             f"- Problems: **{len(res['problems'])}** {res['problems'][:5] or ''}", "",
             "| Phase | p50 (ms) | p95 (ms) | mean (ms) |", "|---|---|---|---|"]
    lines += [f"| {k} | {m['p50']:.0f} | {m['p95']:.0f} | {m['mean']:.0f} |" for k, m in res["phases"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--mcp", action="store_true", help="record through a real MCP server over HTTP")
    parser.add_argument("--llm-delay", type=float, default=0.0, help="simulated LLM latency (seconds)")
    parser.add_argument("--out", type=Path, default=ROOT / "LOAD_TEST_REPORT.md")
    args = parser.parse_args()

    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        path = tmp / "confirmed_reservations.txt"
        if args.mcp:
            with running_mcp_server(path) as url:
                graph, notifier = build_load_graph(McpRecorder(url, TOKEN), tmp, llm_delay=args.llm_delay)
                res = run_load(graph, notifier, path, args.users, args.workers)
        else:
            graph, notifier = build_load_graph(FileRecorder(path), tmp, llm_delay=args.llm_delay)
            res = run_load(graph, notifier, path, args.users, args.workers)

    report = render_report(res, "MCP server" if args.mcp else "direct file fallback")
    args.out.write_text(report, encoding="utf-8")
    print(report)
    raise SystemExit(1 if res["problems"] else 0)


if __name__ == "__main__":
    main()
