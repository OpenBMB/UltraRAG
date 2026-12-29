"""Every image manifest row must keep linking to its source PDF page."""

import asyncio
import json
import runpy
from pathlib import Path

import pytest

from ultrarag.server import local_server_mode


def _pdf(path, colors):
    pymupdf = pytest.importorskip("pymupdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as doc:
        for color in colors:
            page = doc.new_page(width=24, height=20)
            page.draw_rect(page.rect, color=color, fill=color)
        doc.save(path)


def _render(source, output):
    script = Path(__file__).resolve().parents[3] / "servers/corpus/src/corpus.py"
    with local_server_mode():
        build = runpy.run_path(str(script))["build_image_corpus"]
    asyncio.run(build(str(source), str(output)))
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_same_named_pdfs_do_not_overwrite_each_others_pages(tmp_path):
    source = tmp_path / "source"
    files = [
        source / "2023" / "report.pdf",
        source / "2024" / "report.pdf",
        source / "other" / "overview.pdf",
    ]
    _pdf(files[0], [(1, 0, 0), (0, 1, 0)])
    _pdf(files[1], [(0, 0, 1)])
    _pdf(files[2], [(0, 1, 1)])
    expected = []
    for i, path in enumerate(files):
        reference = tmp_path / f"individual-{i}" / "rows.jsonl"
        for row in _render(path, reference):
            expected.append((reference.parent / row["image_path"]).read_bytes())

    output = tmp_path / "combined" / "rows.jsonl"
    rows = _render(source, output)
    assert [row["id"] for row in rows] == list(range(4))
    assert len({row["image_id"] for row in rows}) == 4
    assert len({row["image_path"] for row in rows}) == 4
    assert [(output.parent / row["image_path"]).read_bytes() for row in rows] == expected
    assert rows[-1]["image_id"] == "overview/page_0.jpg"
    assert rows[-1]["image_path"] == "image/overview/page_0.jpg"
