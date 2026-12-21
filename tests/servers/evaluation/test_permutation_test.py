"""Tests for ``_permutation_test_two_sided`` in the ``evaluation`` MCP server.

The function is lifted out of the source with ``ast`` (see
``test_normalize_text.py``) so the MCP app does not have to be imported.
"""

import ast
import random
from pathlib import Path

import pytest

EVALUATION_SRC = (
    Path(__file__).resolve().parents[3] / "servers" / "evaluation" / "src" / "evaluation.py"
)

_WANTED = {"_mean", "_permutation_test_two_sided"}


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
    namespace = {"random": random}
    exec(compile(module, str(EVALUATION_SRC), "exec"), namespace)
    return namespace


permutation_test = _load()["_permutation_test_two_sided"]


def test_p_value_is_never_zero():
    # Every query improves by the same amount: no resample can beat the observed
    # mean, but the observed labelling itself counts, so p = 1 / (n + 1).
    random.seed(0)
    assert permutation_test([0.1] * 20, n_resamples=100) == pytest.approx(1 / 101)


def test_p_value_bounds():
    random.seed(0)
    p = permutation_test([0.3, -0.1, 0.2, 0.0, -0.2, 0.1], n_resamples=500)
    assert 1 / 501 <= p <= 1.0


def test_no_difference_gives_p_one():
    random.seed(0)
    assert permutation_test([0.0] * 10, n_resamples=200) == pytest.approx(1.0)


def test_empty_diffs():
    assert permutation_test([], n_resamples=100) == 1.0
