"""Tests for template path validation in the ``prompt`` MCP server.

The ``prompt`` server lives under ``servers/prompt/src`` rather than inside the
installable ``ultrarag`` package, so its module is made importable here without
installing each server separately.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PROMPT_SRC = ROOT / "servers" / "prompt" / "src"
sys.path.insert(0, str(PROMPT_SRC))

import prompt  # noqa: E402


def test_check_passages_renders_bundled_template(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = prompt.check_passages(["Ada"], [["doc"]], "prompt/check_passages.jinja")
    assert "Ada" in result[0]


def test_check_passages_rejects_absolute_path_outside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    secret = tmp_path / "secret.jinja"
    secret.write_text("TOPSECRET", encoding="utf-8")
    with pytest.raises(ValueError):
        prompt.check_passages(["q"], [["p"]], str(secret))


def test_check_passages_rejects_non_template_file(monkeypatch):
    monkeypatch.chdir(ROOT)
    with pytest.raises(ValueError):
        prompt.check_passages(["q"], [["p"]], str(PROMPT_SRC / "prompt.py"))


def test_check_passages_rejects_symlink_escaping_project(tmp_path, monkeypatch):
    secret = tmp_path / "secret.jinja"
    secret.write_text("TOPSECRET", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "link.jinja").symlink_to(secret)
    monkeypatch.chdir(project)
    with pytest.raises(ValueError):
        prompt.check_passages(["q"], [["p"]], "link.jinja")
