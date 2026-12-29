from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from compression_demo import cli
from compression_demo import gpu_benchmarks as bench
from compression_demo.gpu_benchmarks import (
    GPUBenchmarkRun,
    build_gpu_benchmark_plan,
    format_gpu_benchmark_plan,
    summarize_gpu_benchmark_results,
)
from compression_demo.gpu_report import write_gpu_benchmark_report

SETTINGS = {
    "models": ("Qwen/Qwen3-8B",),
    "variants": ("bf16", "fp8-dynamic", "fp8-dynamic-kv"),
    "kernels": ("sdpa", "vllm"),
    "prompts": ("hello",),
    "max_new_tokens": 8,
    "warmup_runs": 1,
    "repeat_runs": 2,
    "output_json": "outputs/out.json",
    "report_html": "outputs/out.html",
}

# It accepts the options of vLLM, writes the log line with the size, and answers two requests.
STAND_IN_SERVER = """
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if "broken" in sys.argv:
    print("CUDA out of memory")
    raise SystemExit(3)

class Handler(BaseHTTPRequestHandler):
    def answer(self, body):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_GET(self):
        self.answer({})

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tokens = len(asked["prompt"]) * asked["max_tokens"]
        text = " ".join(sys.argv[1:])
        usage = {"prompt_tokens": 23, "completion_tokens": tokens}
        self.answer({"usage": usage, "choices": [{"text": text}]})

print("INFO gpu_model_runner.py:5188] Model loading took 8.80 GiB memory and 7s", flush=True)
port = int(sys.argv[sys.argv.index("--port") + 1])
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


@pytest.fixture
def stand_in_vllm(tmp_path, monkeypatch):
    """Replace vLLM by a small server, and PyTorch by a module that sees a GPU."""
    package = tmp_path / "vllm" / "entrypoints" / "openai"
    package.mkdir(parents=True)
    (package / "api_server.py").write_text(STAND_IN_SERVER)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    cuda = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    memory = iter([1.0, 20.0, 22.0, 23.0, 22.5])
    monkeypatch.setattr(bench, "_nvidia_smi_used_memory_gib", lambda device: next(memory))


def run_with_stand_in(model: str, variant: str) -> GPUBenchmarkRun:
    return bench.run_single_gpu_benchmark(
        model_name=model,
        variant=variant,
        kernel="vllm",
        prompts=("one", "two"),
        max_new_tokens=32,
        warmup_runs=1,
        repeat_runs=2,
    )


def test_vllm_run_measures_speed_and_memory(stand_in_vllm) -> None:
    run = run_with_stand_in("Qwen/Qwen3-8B", "fp8-dynamic-kv")

    assert run.status == "ok", run.error
    assert run.model_memory_gib == 8.80
    assert run.gpu_memory_delta_gib == 22.0
    assert (run.input_tokens, run.generated_tokens) == (23, 64)
    assert run.generated_tokens_per_second and run.generated_tokens_per_second > 0
    options = run.response_preview or ""
    assert "--quantization=fp8_per_block --kv-cache-dtype=fp8" in options
    assert "--revision b968826d9c46dd6066d109eabc6255188de91218" in options


def test_a_server_that_stops_is_reported_with_its_log(stand_in_vllm, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "broken").mkdir()

    run = run_with_stand_in("broken", "bf16")

    assert run.status == "failed"
    assert "exit code 3" in (run.error or "")
    assert "CUDA out of memory" in (run.error or "")


def test_cleanup_stops_only_private_server_group(monkeypatch) -> None:
    import signal
    import subprocess
    from unittest.mock import Mock, call

    process = Mock(pid=456)
    process.wait.side_effect = [subprocess.TimeoutExpired("vllm", 10), 0]
    signals = Mock()
    monkeypatch.setattr(bench, "os", Mock(killpg=signals))
    bench.os.name = "posix"
    bench._stop_server(process)
    assert signals.call_args_list == [call(456, signal.SIGTERM), call(456, signal.SIGKILL)]
    assert process.wait.call_args_list == [call(timeout=10), call(timeout=5)]


def test_plan_runs_fp8_only_in_vllm() -> None:
    plan = build_gpu_benchmark_plan(**SETTINGS)

    assert plan["total_runs"] == 4  # bf16 twice, both FP8 variants once
    assert [item["variant"] for item in plan["skipped_runs"]] == ["fp8-dynamic", "fp8-dynamic-kv"]
    assert "Skipped:      2" in format_gpu_benchmark_plan(plan)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"repeat_runs": 0}, "repeat_runs must be a positive integer"),
        ({"variants": ("int3",)}, "Unknown GPU benchmark variant"),
        ({"vllm_gpu_memory_utilization": 1.5}, "between 0 and 1"),
    ],
)
def test_wrong_settings_are_refused(change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_gpu_benchmark_plan(**{**SETTINGS, **change})


def test_nvidia_smi_memory_parser_reads_mib_values() -> None:
    assert bench._parse_nvidia_smi_used_memory_gib("1024\n") == 1.0
    assert bench._parse_nvidia_smi_used_memory_gib("2048 MiB\n") == 2.0
    assert bench._parse_nvidia_smi_used_memory_gib("not available\n") is None


def example_run(variant: str, speed: float, weights: float) -> GPUBenchmarkRun:
    return GPUBenchmarkRun(
        model="model-a",
        variant=variant,
        variant_label=variant,
        kernel="vllm",
        kernel_label="vLLM",
        status="ok",
        generated_tokens_per_second=speed,
        model_memory_gib=weights,
        gpu_memory_delta_gib=22.0,
    )


def test_summary_and_report_compare_with_the_16_bit_run(tmp_path) -> None:
    runs = bench._apply_compression_ratios(
        [example_run("bf16", 10, 16), example_run("fp8-dynamic", 18, 8)]
        + [example_run("fp8-dynamic-kv", 5, 8)]
    )
    summary = summarize_gpu_benchmark_results(runs)
    assert summary["ok_runs"] == 3
    assert summary["fastest"]["variant"] == "fp8-dynamic"
    assert summary["best_compression"]["compression_ratio_vs_bf16"] == 2.0

    report = tmp_path / "report.html"
    payload = bench._result_payload(environment={}, config={}, runs=runs)
    write_gpu_benchmark_report(payload, str(report))
    text = report.read_text(encoding="utf-8")
    assert "model-a / fp8-dynamic / vllm measured 1.80x the BF16" in text
    assert "model-a / fp8-dynamic-kv / vllm measured 0.50x the BF16" in text
    assert "No successful measurements." not in text


def test_report_escapes_all_user_text(tmp_path) -> None:
    text = "<b>source & label</b>"
    row = {
        "model": text,
        "variant": text,
        "kernel": text,
        "status": "ok",
        "generated_tokens_per_second": 8,
        "error": text,
    }
    output = tmp_path / "report.html"
    write_gpu_benchmark_report(
        {"config": {"models": [text]}, "runs": [row], "summary": {"fastest": row}},
        str(output),
    )
    report = output.read_text()
    assert text not in report
    assert "&lt;b&gt;source &amp; label&lt;/b&gt;" in report


@pytest.mark.parametrize(("ok_runs", "expected"), [(1, 0), (0, 1)])
def test_exit_code_tells_whether_something_was_measured(monkeypatch, ok_runs, expected) -> None:
    summary = {"ok_runs": ok_runs, "skipped_runs": 0, "failed_runs": 1 - ok_runs}
    config = {"output_json": "a.json", "report_html": "a.html"}
    monkeypatch.setattr(
        cli, "run_gpu_benchmarks", lambda **settings: {"summary": summary, "config": config}
    )
    assert cli.main(["gpu-benchmark"]) == expected
