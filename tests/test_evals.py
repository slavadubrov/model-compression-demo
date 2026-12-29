from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from compression_demo import evals
from compression_demo.evals import (
    build_lm_eval_command,
    build_quality_eval_plan,
    calculate_perplexity,
    format_quality_eval_plan,
    read_lm_eval_scores,
    summarize_quality_results,
)

ROOT = Path(__file__).resolve().parents[1]
LIMITS = {
    "max_perplexity_delta_pct": 5.0,
    "max_task_regression": 0.02,
    "require_long_context_anchor": True,
}


def plan(**settings):
    return build_quality_eval_plan(base_model="base", compressed_model="compressed", **settings)


def lm_eval(base: float, compressed: float) -> dict:
    return {
        "base": {"returncode": 0, "scores": {"hellaswag": base}},
        "compressed": {"returncode": 0, "scores": {"hellaswag": compressed}},
    }


@pytest.mark.parametrize("size", [5, 6])
def test_perplexity_counts_every_target_once(size):
    torch = pytest.importorskip("torch")
    seen = []

    class Model:
        device = "cpu"

        def __call__(self, inputs, labels):
            assert torch.equal(inputs, labels)
            targets = labels[0, 1:]
            seen.extend(targets.tolist())
            return SimpleNamespace(loss=targets.float().mean())

    def tokenizer(text, **kwargs):
        return SimpleNamespace(input_ids=torch.arange(size).unsqueeze(0))

    score = calculate_perplexity(Model(), tokenizer, ["text"], max_tokens=size, stride=4)
    assert seen == list(range(1, size))
    assert score == pytest.approx(torch.exp(torch.tensor(size / 2)).item())


def test_plan_runs_all_checks_or_the_one_of_the_mode() -> None:
    assert plan().checks == (
        "generation comparison",
        "perplexity comparison",
        "long-context anchor probe",
        "task metrics via lm_eval",
    )
    assert plan(mode="generation").checks == ("generation comparison",)
    assert "long-context anchor probe" not in plan(long_context_tokens=0).checks
    assert "lm_eval" in plan().required_modules
    assert "lm_eval" not in plan(mode="perplexity").required_modules


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"mode": "surprise"}, "mode must be one of"),
        ({"stride": 0}, "stride must be a positive integer"),
        ({"max_task_regression": -0.1}, "max_task_regression must be zero or greater"),
    ],
)
def test_wrong_settings_are_refused(settings: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        plan(**settings)


def test_dry_run_names_the_limits_and_the_missing_packages(monkeypatch) -> None:
    monkeypatch.setattr(evals, "installed", lambda name: False)
    text = format_quality_eval_plan(plan())

    assert "Salesforce/wikitext / wikitext-2-raw-v1 / test, may rise by 5.0%" in text
    assert "hellaswag, 50 questions, score may fall by 0.02" in text
    assert "make install-quality" in text


def test_lm_eval_writes_its_results_to_a_folder() -> None:
    command = build_lm_eval_command(
        model=str(ROOT), task="hellaswag", output_path="scores", limit=10
    )

    assert command[1:5] == ["-m", "lm_eval", "--model", "hf"]
    assert f"pretrained={ROOT}" in command
    assert command[-4:] == ["--output_path", "scores", "--limit", "10"]


def test_scores_are_read_from_a_results_file_of_lm_eval(tmp_path) -> None:
    saved = ROOT / "tests/data/lm_eval_0.4.13_results.json"
    folder = tmp_path / ".__tiny"  # lm_eval adds a folder with the name of the model
    folder.mkdir()
    (folder / "results_2026-12-29T18-05-29.617252.json").write_text(saved.read_text())

    assert read_lm_eval_scores(tmp_path, "hellaswag") == {"hellaswag": 0.2}
    assert read_lm_eval_scores(tmp_path, "arc_easy") == {}
    assert read_lm_eval_scores(tmp_path / "empty", "hellaswag") == {}


def test_everything_within_the_limits_passes() -> None:
    results = {
        "perplexity": {"relative_delta_pct": 1.5},
        "long_context": {"base_contains_anchor": True, "compressed_contains_anchor": True},
        "lm_eval": lm_eval(0.52, 0.50),  # one question of 50
    }
    summary = summarize_quality_results(results, **LIMITS)
    assert summary == {"verdict": "pass", "failures": [], "warnings": []}


@pytest.mark.parametrize(
    ("results", "reason"),
    [
        ({"perplexity": {"relative_delta_pct": 6.0}}, "perplexity rose by 6.00%"),
        ({"lm_eval": lm_eval(0.52, 0.48)}, "hellaswag score fell by 0.0400"),
        (
            {"long_context": {"base_contains_anchor": True, "compressed_contains_anchor": False}},
            "the compressed model did not find the hidden sentence",
        ),
        (
            {"lm_eval": {**lm_eval(0.5, 0.5), "compressed": {"returncode": 1, "scores": {}}}},
            "lm_eval stopped with exit code 1 for the compressed model",
        ),
    ],
)
def test_each_check_can_fail(results: dict, reason: str) -> None:
    summary = summarize_quality_results(results, **LIMITS)

    assert summary["verdict"] == "fail"
    assert reason in summary["failures"][0]


@pytest.mark.parametrize(
    ("results", "reason"),
    [
        (
            {"long_context": {"base_contains_anchor": False, "compressed_contains_anchor": False}},
            "the original did not find the hidden sentence",
        ),
        (
            {"lm_eval": {side: {"returncode": 0, "scores": {}} for side in ("base", "compressed")}},
            "lm_eval wrote no score",
        ),
    ],
)
def test_a_check_that_says_nothing_asks_for_a_person(results: dict, reason: str) -> None:
    summary = summarize_quality_results(results, **LIMITS)

    assert summary["verdict"] == "needs_review"
    assert reason in summary["warnings"][0]


def test_saved_report_under_the_present_rules() -> None:
    report = json.loads((ROOT / "reports/Qwen3-0.6B-W8A16-quality.json").read_text())
    again = report["checked_again"]
    lm_eval_runs = {
        side: {"returncode": report["lm_eval"][side]["returncode"], "scores": again["scores"][side]}
        for side in ("base", "compressed")
    }
    for side, scores in again["scores"].items():  # read by hand from the table that lm_eval printed
        assert f"|acc_norm| {scores['hellaswag']:.2f}|" in report["lm_eval"][side]["stdout"]

    summary = summarize_quality_results({**report, "lm_eval": lm_eval_runs}, **LIMITS)
    assert summary == again["summary"]
