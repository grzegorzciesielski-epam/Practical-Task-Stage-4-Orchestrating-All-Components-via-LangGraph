"""Shared offline fixtures: hash embeddings, in-memory Qdrant, scripted chat model."""
import hashlib
import math
import re

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from qdrant_client import QdrantClient

from parking_bot import db
from parking_bot.guardrails import SensitiveDataGuard, denylist_from_documents
from parking_bot.vectorstore import ParkingVectorStore, load_static_documents

DIM = 256
STOPWORDS = {"what", "is", "the", "of", "a", "an", "to", "and", "or", "in", "at", "for", "are", "do",
             "does", "how", "i", "you", "my", "me", "can", "it", "this", "that", "with", "on", "by"}


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings (no network); similar words -> similar vectors."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if tok in STOPWORDS:
                continue
            vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


class ScriptedChatModel(BaseChatModel):
    """Returns pre-scripted AIMessages in order; ignores bind_tools."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class RecordingNotifier:
    """Captures admin requests instead of sending them (optionally fails like a dead SMTP server)."""

    def __init__(self, fail: bool = False):
        self.sent: list[tuple[str, str]] = []
        self.fail = fail

    def send(self, subject, body):
        if self.fail:
            raise OSError("SMTP down")
        self.sent.append((subject, body))


class RecordingRecorder:
    """Captures recorded reservations instead of calling the MCP server (optionally fails like a dead server)."""

    def __init__(self, fail: bool = False):
        self.records: list[tuple] = []
        self.fail = fail

    def record(self, name, car_number, period, approved_at):
        if self.fail:
            raise ConnectionError("MCP server down")
        self.records.append((name, car_number, period, approved_at))


MCP_TOKEN = "s3cret-token"


@pytest.fixture
def mcp_server(tmp_path):
    """Real MCP server (uvicorn in a thread) on a free local port; yields (url, output file)."""
    from evaluation.load_test import running_mcp_server
    path = tmp_path / "reservations.txt"
    with running_mcp_server(path, MCP_TOKEN) as url:
        yield url, path


@pytest.fixture
def notifier():
    return RecordingNotifier()


@pytest.fixture
def recorder():
    return RecordingRecorder()


@pytest.fixture(scope="session")
def docs():
    return load_static_documents()


@pytest.fixture
def vectorstore(docs):
    vs = ParkingVectorStore(HashEmbeddings(), client=QdrantClient(":memory:"), collection="test")
    vs.ingest(docs)
    return vs


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "parking.db"
    db.init_db(path)
    return path


@pytest.fixture(scope="session")
def guard(docs):
    return SensitiveDataGuard(denylist_from_documents(docs))
