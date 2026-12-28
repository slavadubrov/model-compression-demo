from __future__ import annotations

from compression_demo.catalog import ALGORITHMS
from compression_demo.recipes import recipe_snippet


def test_every_catalog_algorithm_has_recipe_or_explicit_stub_status() -> None:
    for key, algorithm in ALGORITHMS.items():
        snippet = recipe_snippet(key)
        assert snippet.strip()
        if "stub" in algorithm.status or "roadmap" in algorithm.status:
            assert "stub" in snippet.lower() or "outside" in snippet.lower()


def test_fp8_recipe_saves_compressed_checkpoint() -> None:
    snippet = recipe_snippet("fp8-dynamic")

    assert 'device_map="auto"' in snippet
    assert "save_compressed=True" in snippet


def test_revision_for_hub_and_local_inputs(tmp_path, monkeypatch):
    import json
    import re

    import pytest

    from compression_demo.revisions import revision_for

    monkeypatch.delenv("COMPRESSION_DEMO_REVISIONS", raising=False)
    assert revision_for(str(tmp_path)) is None
    for name in ("Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B", "wikitext"):
        assert re.fullmatch("[0-9a-f]{40}", revision_for(name) or "")
    with pytest.raises(ValueError, match="commit SHA"):
        revision_for("example/model")
    for value in ("main", "a" * 7, "z" * 40, 123):
        monkeypatch.setenv("COMPRESSION_DEMO_REVISIONS", json.dumps({"example/model": value}))
        with pytest.raises(ValueError, match="commit SHA"):
            revision_for("example/model")
    monkeypatch.setenv("COMPRESSION_DEMO_REVISIONS", json.dumps({"example/model": "a" * 40}))
    assert revision_for("example/model") == "a" * 40


def test_recipe_snippets_use_pinned_inputs():
    import ast

    from compression_demo.revisions import REVISIONS

    for key in ("gptq-w4a16", "rtn-w8a16", "fp8-dynamic"):
        snippet = recipe_snippet(key)
        ast.parse(snippet)
        assert REVISIONS["Qwen/Qwen3-8B"] in snippet
    assert REVISIONS["wikitext"] in recipe_snippet("gptq-w4a16")
