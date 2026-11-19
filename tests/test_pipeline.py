"""Full pipeline: chat -> administrator approval -> recording, with the real MCP server and several bookings."""
from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from parking_bot.graph import build_graph
from parking_bot.recorder import McpRecorder
from tests.conftest import MCP_TOKEN, ScriptedChatModel, tool_call


def _args(car="WX 12345"):
    day = datetime.now() + timedelta(days=5)
    return dict(first_name="John", surname="Smith", car_number=car,
                start=day.replace(hour=9, minute=0).isoformat(), end=day.replace(hour=18, minute=0).isoformat())


def _booking_script(car="WX 12345", call_id="call_1"):
    """Scripted LLM replies for one booking: submit tool call, then the administrator draft."""
    return [tool_call("submit_reservation_details", _args(car), call_id), AIMessage("Please approve.")]


def _graph(responses, vectorstore, guard, db_path, notifier, recorder):
    return build_graph(llm=ScriptedChatModel(responses=responses), vectorstore=vectorstore, guard=guard,
                       db_path=db_path, notifier=notifier, recorder=recorder)


CFG = {"configurable": {"thread_id": "t1"}}


def _book(graph, text="book me a space"):
    return graph.invoke({"messages": [HumanMessage(text)]}, CFG)


def _decide(graph, approved, comment=""):
    return graph.invoke(Command(resume={"approved": approved, "comment": comment}), CFG)


def test_full_flow_through_real_mcp_server(vectorstore, guard, db_path, notifier, mcp_server):
    url, path = mcp_server
    graph = _graph(_booking_script(), vectorstore, guard, db_path, notifier, McpRecorder(url, MCP_TOKEN))
    paused = _book(graph)
    assert paused["__interrupt__"] and not path.exists()  # nothing is written before the admin decides
    out = _decide(graph, True)
    res = paused["reservation"]
    assert path.read_text().strip() == (f"John Smith | WX 12345 | {res['start']} - {res['end']} | "
                                        f"{out['admin_decision']['decided_at']}")
    assert out["record_result"] == {"recorded": True, "via": "mcp"}
    assert "approved" in out["messages"][-1].text


def test_wrong_mcp_token_falls_back_to_direct_file_write(vectorstore, guard, db_path, notifier, mcp_server,
                                                         monkeypatch, tmp_path):
    from parking_bot.config import get_settings
    url, mcp_path = mcp_server
    monkeypatch.setattr(get_settings(), "storage_dir", tmp_path / "fallback")
    recorder = McpRecorder(url, "wrong-token", retries=0)
    graph = _graph(_booking_script(), vectorstore, guard, db_path, notifier, recorder)
    _book(graph)
    out = _decide(graph, True)
    assert out["record_result"] == {"recorded": True, "via": "file"}
    assert not mcp_path.exists()
    assert (tmp_path / "fallback" / "confirmed_reservations.txt").read_text().startswith("John Smith | WX 12345 | ")


def test_second_booking_in_same_conversation_is_recorded_separately(vectorstore, guard, db_path, notifier,
                                                                    recorder):
    script = _booking_script("WX 11111", "c1") + _booking_script("WX 22222", "c2")
    graph = _graph(script, vectorstore, guard, db_path, notifier, recorder)
    first = _book(graph)
    _decide(graph, True)
    second = _book(graph, "and another one please")
    out = _decide(graph, True)
    assert [r[1] for r in recorder.records] == ["WX 11111", "WX 22222"]
    assert first["reservation"]["id"] != second["reservation"]["id"]
    assert len(notifier.sent) == 2 and out["reservation"]["car_number"] == "WX 22222"


def test_rejected_booking_is_skipped_and_the_next_one_recorded(vectorstore, guard, db_path, notifier, recorder):
    script = _booking_script("WX 11111", "c1") + _booking_script("WX 22222", "c2")
    graph = _graph(script, vectorstore, guard, db_path, notifier, recorder)
    _book(graph)
    assert "rejected" in _decide(graph, False, "Zone full")["messages"][-1].text
    _book(graph, "different period then")
    _decide(graph, True)
    assert [r[1] for r in recorder.records] == ["WX 22222"]
