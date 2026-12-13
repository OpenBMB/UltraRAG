import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from ultrarag.server import local_server_mode


@pytest.fixture
def evaluate(monkeypatch):
    # Exact match does not need the optional ROUGE scorer initialized at import.
    monkeypatch.setitem(sys.modules, "rouge_score", Mock())
    server = (
        Path(__file__).resolve().parents[3] / "servers/evaluation/src/evaluation.py"
    )
    with local_server_mode():
        return runpy.run_path(str(server))["evaluate"]


@pytest.mark.parametrize(
    ("predictions", "references"),
    [
        (["Paris"], [["Paris"], ["London"]]),
        (["Paris", "London"], [["Paris"]]),
    ],
)
def test_evaluate_rejects_unpaired_rows(evaluate, predictions, references, tmp_path):
    with pytest.raises(ValueError, match="predictions"):
        evaluate(predictions, references, ["em"], str(tmp_path / "scores.json"))

    assert not list(tmp_path.iterdir())


def test_evaluate_scores_every_aligned_row(evaluate, tmp_path):
    result = evaluate(
        ["Paris", "Rome"],
        [["Paris"], ["London"]],
        ["em"],
        str(tmp_path / "scores.json"),
    )

    assert result["eval_res"] == {"em": [1.0, 0.0], "avg_em": 0.5}
