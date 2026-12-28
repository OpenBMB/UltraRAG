import runpy
from pathlib import Path

import pytest

from ultrarag.server import local_server_mode


@pytest.fixture
def trec(tmp_path):
    pytest.importorskip("rouge_score")
    pytest.importorskip("pytrec_eval")
    server = Path(__file__).resolve().parents[3] / "servers/evaluation/src/evaluation.py"
    with local_server_mode():
        tools = runpy.run_path(str(server))
    qrels, run = tmp_path / "qrels", tmp_path / "run"
    qrels.write_text("1 0 a 1\n2 0 b 1\n", encoding="utf-8")
    run.write_text(
        "1 Q0 a 1 2 run\n2 Q0 z 1 2 run\n2 Q0 b 2 1 run\n",
        encoding="utf-8",
    )
    return tools, str(qrels), str(run), str(tmp_path / "scores.json")


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (["precision"], {"P@1": 0.5}),
        (["map"], {"map": 0.75}),
        (["mrr"], {"mrr": 0.75}),
    ],
)
def test_only_requested_metrics_are_reported(trec, metrics, expected):
    tools, qrels, run, dest = trec
    assert tools["evaluate_trec"](run, qrels, metrics, [1], dest)["eval_res"] == expected


def test_requested_zero_is_not_filtered_out(trec):
    tools, qrels, run, dest = trec
    Path(run).write_text("1 Q0 other 1 1 run\n2 Q0 other 1 1 run\n", encoding="utf-8")
    assert tools["evaluate_trec"](run, qrels, ["map"], [1], dest)["eval_res"] == {"map": 0.0}
