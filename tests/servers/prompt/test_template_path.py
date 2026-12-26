"""Tests for template path validation in the ``prompt`` MCP server."""

import sys
from pathlib import Path

import pytest

PROMPT_SRC = Path(__file__).resolve().parents[3] / "servers" / "prompt" / "src"
sys.path.insert(0, str(PROMPT_SRC))

import prompt  # noqa: E402


def test_absolute_path_outside_project_is_rejected(tmp_path):
    secret = tmp_path / "secret.jinja"
    secret.write_text("top secret")
    with pytest.raises(ValueError):
        prompt.load_prompt_template(str(secret))
    with pytest.raises(ValueError):
        prompt.qa_boxed(["q"], str(secret))


def test_non_template_file_is_rejected():
    with pytest.raises(ValueError):
        prompt.load_prompt_template("pyproject.toml")
    with pytest.raises(ValueError):
        prompt.load_prompt_template("/etc/hosts")


def test_bundled_template_is_still_loaded():
    assert prompt.qa_boxed(["What?"], "prompt/qa_boxed.jinja")


def test_symlink_pointing_outside_project_is_rejected(tmp_path, monkeypatch):
    secret = tmp_path / "outside" / "secret.jinja"
    secret.parent.mkdir()
    secret.write_text("top secret")
    project = tmp_path / "project"
    project.mkdir()
    (project / "link.jinja").symlink_to(secret)
    monkeypatch.chdir(project)
    with pytest.raises(ValueError):
        prompt.load_prompt_template("link.jinja")
