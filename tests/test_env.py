"""Tests for .env loading. They use temp files and restore os.environ, so no real .env is touched."""
import importlib
import os
from pathlib import Path
from unittest import mock

import pytest

import rag
from rag.config import Config, load_env

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def restore_environ():
    """Snapshot os.environ and put it back after each test so loaded values never leak."""
    with mock.patch.dict(os.environ):
        yield


def _write_env(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_env_reads_values_from_file(tmp_path):
    os.environ.pop("DOTENV_TEST_KEY", None)
    assert load_env(_write_env(tmp_path, "DOTENV_TEST_KEY=from-file\n")) is True
    assert os.environ["DOTENV_TEST_KEY"] == "from-file"


def test_real_environment_variable_wins_over_file(tmp_path):
    os.environ["DOTENV_TEST_KEY"] = "from-shell"
    load_env(_write_env(tmp_path, "DOTENV_TEST_KEY=from-file\n"))
    assert os.environ["DOTENV_TEST_KEY"] == "from-shell"


def test_missing_env_file_is_not_an_error(tmp_path):
    assert load_env(tmp_path / "does-not-exist.env") is False


def test_config_picks_up_values_from_env_file(tmp_path):
    os.environ.pop("RAG_TOP_K", None)
    load_env(_write_env(tmp_path, "RAG_TOP_K=7\n"))
    assert Config().top_k == 7


def test_env_example_parses_despite_inline_comments():
    """.env.example has lines like `RAG_LLM=anthropic   # anthropic | azure | offline`."""
    for name in ("RAG_EMBEDDER", "RAG_LLM"):
        os.environ.pop(name, None)
    load_env(REPO_ROOT / ".env.example")
    assert os.environ["RAG_EMBEDDER"] == "tfidf"
    assert os.environ["RAG_LLM"] == "anthropic"


def test_importing_package_loads_env(monkeypatch):
    calls = []
    with monkeypatch.context() as m:
        m.setattr("rag.config.load_env", lambda *args, **kwargs: calls.append(1))
        importlib.reload(rag)
    importlib.reload(rag)        # put the real load_env back on the package
    assert calls == [1]
