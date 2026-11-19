import pytest

from parking_bot.config import Settings
from parking_bot.recorder import FileRecorder, McpRecorder, build_recorder
from tests.conftest import MCP_TOKEN as TOKEN

ARGS = ("John Smith", "WX 12345", "2026-12-01T09:00 - 2026-12-01T18:00", "2026-11-20T10:15:00")


def test_file_recorder_writes_line(tmp_path):
    FileRecorder(tmp_path / "r.txt").record(*ARGS)
    assert (tmp_path / "r.txt").read_text().strip() == " | ".join(ARGS)


def test_build_recorder_uses_mcp_only_when_a_token_is_configured(tmp_path):
    no_token = Settings(_env_file=None, storage_dir=tmp_path)
    with_token = Settings(_env_file=None, storage_dir=tmp_path, mcp_auth_token=TOKEN)
    assert isinstance(build_recorder(no_token), FileRecorder)
    assert build_recorder(no_token).path == tmp_path / "confirmed_reservations.txt"
    assert isinstance(build_recorder(with_token), McpRecorder)
    assert build_recorder(with_token).url == "http://127.0.0.1:8765/mcp"


def test_mcp_recorder_writes_through_the_server(mcp_server):
    url, path = mcp_server
    McpRecorder(url, TOKEN).record(*ARGS)
    assert path.read_text().strip() == " | ".join(ARGS)


def test_mcp_recorder_with_wrong_token_is_rejected_and_writes_nothing(mcp_server):
    url, path = mcp_server
    with pytest.raises(Exception):
        McpRecorder(url, "wrong-token", retries=0).record(*ARGS)
    assert not path.exists()


def test_mcp_recorder_surfaces_validation_errors(mcp_server):
    url, path = mcp_server
    with pytest.raises(RuntimeError, match="refused"):
        McpRecorder(url, TOKEN, retries=0).record("Evil | Name", *ARGS[1:])
    assert not path.exists()


def test_mcp_recorder_raises_when_server_is_down():
    with pytest.raises(Exception):
        McpRecorder("http://127.0.0.1:9/mcp", TOKEN, timeout=2, retries=0).record(*ARGS)
