"""Tests for ``eval_with_pytrec`` in the ``evaluation`` MCP server.

As in ``test_normalize_text.py``, the functions under test are lifted out of
the source with ``ast`` so the MCP app does not have to be imported.
"""

import ast
import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

pytrec_eval = pytest.importorskip("pytrec_eval")

EVALUATION_SRC = (
    Path(__file__).resolve().parents[3] / "servers" / "evaluation" / "src" / "evaluation.py"
)

_WANTED = {"_load_qrels", "_load_run", "eval_with_pytrec"}


def _load():
    tree = ast.parse(EVALUATION_SRC.read_text(encoding="utf-8"))
    module = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in _WANTED
        ],
        type_ignores=[],
    )
    app = types.SimpleNamespace(logger=types.SimpleNamespace(error=lambda *a, **k: None))
    namespace = {"Any": Any, "Dict": Dict, "List": List, "Optional": Optional, "app": app}
    exec(compile(module, str(EVALUATION_SRC), "exec"), namespace)
    return namespace


eval_with_pytrec = _load()["eval_with_pytrec"]


def _write(tmp_path, qrels_lines, run_lines):
    qrels = tmp_path / "qrels.txt"
    run = tmp_path / "run.txt"
    qrels.write_text("\n".join(qrels_lines) + "\n", encoding="utf-8")
    run.write_text("\n".join(run_lines) + "\n", encoding="utf-8")
    return str(qrels), str(run)


def test_judged_query_missing_from_run_counts_as_zero(tmp_path):
    # Four judged queries; the run answers q1 and q2 correctly and has nothing
    # for q3 and q4 (e.g. the retriever crashed on them).
    qrels, run = _write(
        tmp_path,
        [f"q{i} 0 d{i} 1" for i in range(1, 5)],
        ["q1 Q0 d1 1 1.0 t", "q2 Q0 d2 1 1.0 t"],
    )

    res = eval_with_pytrec(qrels, run, ["recall", "ndcg", "precision", "mrr", "map"], [1, 10])

    assert set(res["per_query"]) == {"q1", "q2", "q3", "q4"}
    assert res["per_query"]["q3"] == {k: 0.0 for k in res["per_query"]["q1"]}
    assert res["aggregate"]["recall_1"] == pytest.approx(0.5)
    assert res["aggregate"]["ndcg_cut_10"] == pytest.approx(0.5)
    assert res["aggregate"]["recip_rank"] == pytest.approx(0.5)
    assert res["aggregate"]["map"] == pytest.approx(0.5)


def test_empty_run_scores_zero_not_empty(tmp_path):
    qrels, run = _write(tmp_path, ["q1 0 d1 1", "q2 0 d2 1"], [])

    res = eval_with_pytrec(qrels, run, ["recall"], [5])

    assert res["aggregate"] == {"recall_5": 0.0}


def test_query_without_relevant_documents_is_not_added(tmp_path):
    # trec_eval skips queries with no relevant documents; so do we.
    qrels, run = _write(
        tmp_path,
        ["q1 0 d1 1", "q2 0 d2 0"],
        ["q1 Q0 d1 1 1.0 t"],
    )

    res = eval_with_pytrec(qrels, run, ["recall"], [1])

    assert set(res["per_query"]) == {"q1"}
    assert res["aggregate"]["recall_1"] == pytest.approx(1.0)


def test_complete_run_is_unchanged(tmp_path):
    qrels, run = _write(
        tmp_path,
        ["q1 0 d1 1", "q2 0 d2 1"],
        ["q1 Q0 d1 1 1.0 t", "q2 Q0 dx 1 1.0 t", "q2 Q0 d2 2 0.5 t"],
    )

    res = eval_with_pytrec(qrels, run, ["recall", "mrr"], [1])

    assert res["aggregate"]["recall_1"] == pytest.approx(0.5)
    assert res["aggregate"]["recip_rank"] == pytest.approx(0.75)
