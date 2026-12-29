from __future__ import annotations

import json

import pytest

from compression_demo.cli import main

QWEN = ("--model-preset", "qwen3-8b", "--context", "4096", "--concurrency", "4")


@pytest.fixture
def run(capsys):
    def run_command(*args: str) -> str:
        assert main(list(args)) == 0
        return capsys.readouterr().out

    return run_command


def test_estimate_prints_the_parts_and_the_sum(run) -> None:
    out = run("estimate", *QWEN, "--scheme", "w4a16", "--gpu-gib", "24")

    assert "Model:            Qwen3 8B" in out
    assert "8.19 billion, 84.8% in the layers that are compressed" in out
    assert "Weights:          5.55 GiB" in out
    assert "Total target:     10.80 GiB" in out
    assert "Requests in 24 GiB: 25, each with 4096 tokens" in out


def test_estimate_as_json(run) -> None:
    result = json.loads(run("estimate", "--params-b", "7", "--json"))

    assert result["scheme_key"] == "w4a16"
    assert result["total_gib"] > result["weight_gib"]
    assert result["requests_that_fit"] is None


def test_plan_chooses_a_recipe_and_gpus(run) -> None:
    out = run("plan", *QWEN, "--goal", "fit-memory", "--hardware", "ampere")

    assert "Recipe:           gptq-w4a16" in out
    assert "To serve it:      10.80 GiB on the GPU" in out
    assert "NVIDIA A10G 24GB (AWS g5): fits, 13.2 GiB free" in out
    assert "Warning" not in out


def test_plan_warns_when_the_gpu_is_too_old_for_the_recipe(run) -> None:
    out = run("plan", *QWEN, "--hardware", "ampere", "--algorithm", "fp8-dynamic")

    assert "needs compute capability 8.9 or newer, ampere has 8.0" in out


@pytest.mark.parametrize(
    "args",
    [
        ("estimate", "--scheme", "w4a16"),  # no parameter count
        ("estimate", "--hf-config", "does-not-exist.json"),
        ("plan", *QWEN, "--hardware", "cpu"),
        ("quantize", "--algorithm", "rtn-w8a16", "--calibration-file", "prompts.jsonl"),
        ("quality-eval", "--base-model", "a", "--compressed-model", "b", "--stride", "0"),
        ("gpu-benchmark", "--repeat-runs", "0", "--dry-run"),
        ("benchmark-plan", "--algorithms", "awq-w4a16"),
    ],
)
def test_wrong_settings_end_with_exit_code_2(args: tuple[str, ...]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(list(args))
    assert stopped.value.code == 2


def test_missing_packages_end_with_the_install_command(monkeypatch, capsys) -> None:
    monkeypatch.setattr("compression_demo.packages.installed", lambda name: False)

    assert main(["quantize"]) == 1
    assert "Install them with `make install-compression`." in capsys.readouterr().err


@pytest.mark.parametrize(
    ("algorithm", "folder"),
    [
        ("gptq-w4a16", "outputs/Qwen3-8B-W4A16"),
        ("rtn-w8a16", "outputs/Qwen3-8B-W8A16"),
        ("fp8-dynamic", "outputs/Qwen3-8B-FP8-Dynamic"),
    ],
)
def test_all_commands_use_the_same_folder(run, algorithm: str, folder: str) -> None:
    option = ("--algorithm", algorithm)

    assert f"Output:      {folder}\n" in run("quantize", *option, "--dry-run")
    assert folder in run("recipe", *option)
    assert folder in run("serve-command", *option)
    assert folder in run("benchmark-plan", "--algorithms", algorithm)


def test_dry_run_says_which_text_calibrates_the_model(run) -> None:
    file = "examples/representative_calibration.jsonl"

    assert "Calibration: Salesforce/wikitext" in run("quantize", "--dry-run")
    assert f"Calibration: {file}" in run("quantize", "--calibration-file", file, "--dry-run")
    assert "Calibration: none" in run("quantize", "--algorithm", "fp8-dynamic", "--dry-run")


def test_serve_command_has_no_quantization_option(run) -> None:
    out = run(
        "serve-command", "--algorithm", "fp8-dynamic", "--fp8-kv-cache", "--enable-prefix-caching"
    )
    assert out == (
        ".venv-vllm/bin/vllm serve outputs/Qwen3-8B-FP8-Dynamic --host 127.0.0.1 "
        "--max-model-len 32768 --kv-cache-dtype fp8 --enable-prefix-caching\n"
    )


def test_benchmark_plan_compares_with_the_original(run, tmp_path) -> None:
    output = tmp_path / "plan.json"
    printed = json.loads(run("benchmark-plan", "--output-json", str(output)))

    assert printed == json.loads(output.read_text(encoding="utf-8"))
    original, *compressed = printed["rows"]
    assert original["model_path"] == "Qwen/Qwen3-8B"
    assert original["quality_eval_command"] is None
    assert len(compressed) == 3
    for row in compressed:
        assert "--tokenizer Qwen/Qwen3-8B" in row["bench_command"]
        assert "--random-input-len 1024 --random-output-len 256" in row["bench_command"]
        assert row["model_path"] in row["quality_eval_command"]


def test_lists_show_the_names_that_the_options_take(run) -> None:
    assert "gptq-w4a16   4 bits" in run("list-algorithms")
    assert "w4a16         4 bits   5.82 bits" in run("list-schemes")


def test_compare_size(run, tmp_path) -> None:
    for name, size in (("base", 100), ("compressed", 25)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "weights.bin").write_bytes(b"0" * size)

    out = run(
        "compare-size",
        "--base-dir",
        str(tmp_path / "base"),
        "--compressed-dir",
        str(tmp_path / "compressed"),
    )
    assert "Reduction:  75.0%" in out
