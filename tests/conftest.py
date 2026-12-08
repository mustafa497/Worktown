import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("WORKTOWN_EMBEDDER", "hash")
os.environ.setdefault("WORKTOWN_LLM", "fake")
os.environ.setdefault("WORKTOWN_RERANKER", "none")  # offline + deterministic; tests inject fakes

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_rate_limiter(monkeypatch):
    from worktown.harness import guardrails, harness

    monkeypatch.setattr(harness, "_limiter", guardrails.RateLimiter())


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Isolated clients/ + data/ with a copy of the demo client."""
    from worktown import config as C

    clients = tmp_path / "clients"
    shutil.copytree(REPO / "clients" / "demo", clients / "demo",
                    ignore=shutil.ignore_patterns("reports"))
    monkeypatch.setattr(C, "CLIENTS_DIR", clients)
    monkeypatch.setattr(C, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    return tmp_path


@pytest.fixture
def store(workspace):
    from worktown.store import SqliteStore

    return SqliteStore(workspace / "data" / "test.db")


@pytest.fixture
def embedder():
    from worktown.embed import HashEmbedder

    return HashEmbedder()


@pytest.fixture
def demo(workspace, store, embedder):
    """Demo client, ingested."""
    from worktown.config import load_client
    from worktown.ingest.pipeline import run_ingest

    cfg = load_client("demo")
    events = list(run_ingest(cfg, store=store, embedder=embedder))
    assert events[-1]["stage"] == "done"
    return cfg
