from pathlib import Path
from runpy import run_path

import pytest

from ultrarag.server import local_server_mode


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (None, {"mrr", "map", "P@1", "ndcg@1", "recall@1"}),
        (["MRR", "nDCG", "recall"], {"mrr", "ndcg@1", "recall@1"}),
    ],
)
def test_trec_comparison_metrics(
    tmp_path: Path, metrics: list[str] | None, expected: set[str]
) -> None:
    pytest.importorskip("rouge_score")
    pytest.importorskip("pytrec_eval")
    server = (
        Path(__file__).resolve().parents[3] / "servers/evaluation/src/evaluation.py"
    )
    with local_server_mode():
        compare = run_path(str(server))["evaluate_trec_pvalue"]

    qrels = tmp_path / "qrels.txt"
    new = tmp_path / "new.txt"
    old = tmp_path / "old.txt"
    qrels.write_text("q1 0 relevant 1\n", encoding="utf-8")
    new.write_text("q1 Q0 relevant 1 1.0 new\n", encoding="utf-8")
    old.write_text("q1 Q0 other 1 1.0 old\n", encoding="utf-8")

    results = compare(
        run_new_path=str(new),
        run_old_path=str(old),
        qrels_path=str(qrels),
        metrics=metrics,
        ks=[1],
        n_resamples=10,
        save_path=str(tmp_path / "comparison.json"),
    )["eval_res"]

    assert set(results) == expected
    for row in results.values():
        assert row["A_mean"] == 1.0
        assert row["B_mean"] == 0.0
        assert row["diff"] == 1.0
