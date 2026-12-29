"""The non-shuffled Parquet smoke path should only create requested records."""

import runpy
from pathlib import Path

import pandas as pd
import pytest

from ultrarag.server import local_server_mode


@pytest.mark.parametrize(
    ("limit", "shuffle", "materialized"),
    [(2, False, 2), (-1, False, 5), (2, True, 5), (10, False, 5)],
)
def test_parquet_prefix_record_conversion(
    tmp_path, monkeypatch, limit, shuffle, materialized
):
    pytest.importorskip("pyarrow")
    path = tmp_path / "questions.parquet"
    pd.DataFrame({"question": list("abcde"), "answer": list("ABCDE")}).to_parquet(path)
    with local_server_mode():
        script = Path(__file__).resolve().parents[3] / "servers/benchmark/src/benchmark.py"
        benchmark = runpy.run_path(str(script))

    counts = []
    original = pd.DataFrame.to_dict

    def counted(frame, *args, **kwargs):
        counts.append(len(frame))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_dict", counted)
    result = benchmark["get_data"]({
        "path": str(path),
        "key_map": {"q_ls": "question", "gt_ls": "answer"},
        "shuffle": shuffle,
        "limit": limit,
    })
    assert counts == [materialized]
    expected = ["d", "b"] if shuffle else list("abcde")
    if limit > 0:
        expected = expected[:limit]
    assert result == {"q_ls": expected, "gt_ls": [s.upper() for s in expected]}
