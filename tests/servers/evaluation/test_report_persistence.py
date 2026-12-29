"""Persistence checks using the actual locally registered evaluation server."""

import json
import runpy
from datetime import datetime
from pathlib import Path

import pytest

from ultrarag.server import local_server_mode


@pytest.fixture
def save(monkeypatch):
    pytest.importorskip("rouge_score")
    server = Path(__file__).resolve().parents[3] / "servers/evaluation/src/evaluation.py"
    with local_server_mode():
        save = runpy.run_path(str(server))["save_evaluation_results"]

    class Clock(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 2, 3, 4, 5)

    monkeypatch.setitem(save.__globals__, "datetime", Clock)
    return save


def test_same_second_evaluations_keep_distinct_reports(tmp_path, save):
    dest = tmp_path / "reports" / "nq.json"
    for score in (0.0, 0.5, 1.0):
        payload = {"avg_em": score}
        assert save(payload, False, str(dest)) == {"eval_res": payload}

    original = dest.parent / "nq_20260102_030405.json"
    assert json.loads(original.read_text(encoding="utf-8")) == {"avg_em": 0.0}
    reports = [
        json.loads(f.read_text(encoding="utf-8")) for f in dest.parent.glob("*.json")
    ]
    assert sorted(r["avg_em"] for r in reports) == [0.0, 0.5, 1.0]


def test_concurrent_writers_do_not_replace_existing_reports(tmp_path, save):
    from concurrent.futures import ThreadPoolExecutor

    dest = tmp_path / "nq.json"
    first = tmp_path / "nq_20260102_030405.json"
    first.write_bytes(b'{"previous": true}\n')

    def write(i):
        save({"run": i}, False, str(dest))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, range(12)))
    assert first.read_bytes() == b'{"previous": true}\n'
    reports = [
        json.loads(f.read_text(encoding="utf-8"))
        for f in tmp_path.glob("*.json")
        if f != first
    ]
    assert sorted(r["run"] for r in reports) == list(range(12))
