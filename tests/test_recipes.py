from __future__ import annotations

import ast
import json
import re

import pytest

from compression_demo.catalog import ALGORITHMS
from compression_demo.recipes import load_calibration_records, recipe_snippet
from compression_demo.revisions import REVISIONS, WIKITEXT, revision_for


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_printed_recipes_are_python_with_pinned_inputs(algorithm: str) -> None:
    snippet = recipe_snippet(algorithm)

    ast.parse(snippet)
    assert REVISIONS["Qwen/Qwen3-8B"] in snippet
    assert (REVISIONS[WIKITEXT] in snippet) == (algorithm == "gptq-w4a16")


def test_calibration_file_as_jsonl_and_as_text(tmp_path) -> None:
    rows = tmp_path / "prompts.jsonl"
    rows.write_text('{"text": " first "}\n\n{"text": ""}\n{"text": "second"}\n', encoding="utf-8")
    lines = tmp_path / "prompts.txt"
    lines.write_text("first\n\nsecond\n", encoding="utf-8")

    expected = [{"text": "first"}, {"text": "second"}]
    assert load_calibration_records(str(rows)) == expected
    assert load_calibration_records(str(lines)) == expected
    with pytest.raises(ValueError, match="has no text column 'prompt'"):
        load_calibration_records(str(rows), text_column="prompt")


def test_revisions(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("COMPRESSION_DEMO_REVISIONS", raising=False)
    assert revision_for(str(tmp_path)) is None  # a local folder
    for name in REVISIONS:
        assert re.fullmatch("[0-9a-f]{40}", revision_for(name) or "")
    capsys.readouterr()

    assert revision_for("example/model") is None
    assert revision_for("example/model") is None
    assert capsys.readouterr().err.count("example/model: using the newest version") == 1

    monkeypatch.setenv("COMPRESSION_DEMO_REVISIONS", json.dumps({"example/model": "a" * 40}))
    assert revision_for("example/model") == "a" * 40
    for value in ("main", "a" * 7, "z" * 40, 123):
        monkeypatch.setenv("COMPRESSION_DEMO_REVISIONS", json.dumps({"example/model": value}))
        with pytest.raises(ValueError, match="commit SHA"):
            revision_for("example/model")
