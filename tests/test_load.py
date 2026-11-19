"""Concurrent users through the whole pipeline (stub LLM, no network)."""
from evaluation.load_test import (TOKEN, build_load_graph, check_file, is_approved, plate, render_report,
                                  run_load, running_mcp_server)
from parking_bot.recorder import FileRecorder, McpRecorder

USERS = 24


def test_concurrent_users_with_direct_file_recording(guard, tmp_path):
    path = tmp_path / "reservations.txt"
    graph, notifier = build_load_graph(FileRecorder(path), tmp_path, guard)
    res = run_load(graph, notifier, path, USERS, workers=8)
    assert res["problems"] == []
    assert res["approved"] == sum(is_approved(i) for i in range(USERS))
    assert len(path.read_text().splitlines()) == res["approved"] and len(notifier.sent) == USERS
    assert set(res["phases"]) and "Problems: **0**" in render_report(res, "file")


def test_concurrent_users_with_real_mcp_server(guard, tmp_path):
    path = tmp_path / "reservations.txt"
    with running_mcp_server(path) as url:
        graph, notifier = build_load_graph(McpRecorder(url, TOKEN), tmp_path, guard)
        res = run_load(graph, notifier, path, USERS, workers=8)
    assert res["problems"] == []
    assert len(path.read_text().splitlines()) == res["approved"]


def test_check_file_detects_missing_forged_and_duplicate_lines(tmp_path):
    path = tmp_path / "r.txt"
    assert any("missing" in p for p in check_file(path, 3))  # nothing recorded
    good = f"Load Tester | {plate(0)} | a - b | t"
    path.write_text("\n".join([good, good, "Evil | x"]) + "\n")
    problems = " ".join(check_file(path, 3))
    assert "duplicate" in problems and "malformed" in problems
