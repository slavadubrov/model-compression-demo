"""Measure speed and memory of a model on this GPU.

The large packages are imported only inside the functions that run a model, so the
plan, the summary and the tests work without a GPU.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .gpu_report import write_gpu_benchmark_report
from .packages import SetupError, installed, require
from .revisions import revision_for

BYTES_PER_GIB = 1024**3

DEFAULT_GPU_BENCHMARK_MODELS = ("Qwen/Qwen3-8B", "Qwen/Qwen3-0.6B")
DEFAULT_GPU_BENCHMARK_VARIANTS = ("bf16", "fp8-dynamic", "fp8-dynamic-kv")
DEFAULT_GPU_BENCHMARK_KERNELS = ("sdpa", "eager")
DEFAULT_VLLM_MAX_MODEL_LEN = 2048
DEFAULT_VLLM_GPU_MEMORY_UTILIZATION = 0.85
DEFAULT_GPU_BENCHMARK_PROMPTS = (
    "Explain why model quantization changes memory bandwidth pressure.",
    "Give two practical checks before promoting a compressed LLM checkpoint.",
)

VARIANT_LABELS = {
    "bf16": "BF16 baseline",
    "fp16": "FP16 baseline",
    "bnb-int8": "bitsandbytes LLM.int8",
    "bnb-nf4": "bitsandbytes NF4 4-bit",
    "fp8-dynamic": "vLLM dynamic FP8 W8A8",
    "fp8-dynamic-kv": "vLLM dynamic FP8 W8A8 + FP8 KV cache",
}

KERNEL_LABELS = {
    "eager": "Transformers eager attention",
    "sdpa": "PyTorch SDPA default",
    "sdpa-flash": "PyTorch SDPA flash forced",
    "sdpa-math": "PyTorch SDPA math forced",
    "flash-attn-2": "FlashAttention 2",
    "vllm": "vLLM engine",
}

VLLM_VARIANTS = {"bf16", "fp16", "fp8-dynamic", "fp8-dynamic-kv"}
TRANSFORMERS_ONLY_VARIANTS = {"bnb-int8", "bnb-nf4"}


@dataclass(frozen=True)
class GPUBenchmarkRun:
    model: str
    variant: str
    variant_label: str
    kernel: str
    kernel_label: str
    status: str
    error: str | None = None
    load_seconds: float | None = None
    generation_seconds_mean: float | None = None
    generation_seconds_min: float | None = None
    generated_tokens_per_second: float | None = None
    input_tokens: int | None = None
    generated_tokens: int | None = None
    model_memory_gib: float | None = None
    peak_allocated_gib: float | None = None
    peak_reserved_gib: float | None = None
    gpu_memory_delta_gib: float | None = None
    compression_ratio_vs_bf16: float | None = None
    response_preview: str | None = None


def parse_csv(value: str | Iterable[str]) -> tuple[str, ...]:
    """Parse a comma-separated CLI value into a normalized tuple."""

    items = value.split(",") if isinstance(value, str) else value
    parsed = tuple(item.strip() for item in items if item and item.strip())
    if not parsed:
        raise ValueError("Pass at least one value.")
    return parsed


def validate_gpu_benchmark_axes(
    *,
    variants: tuple[str, ...],
    kernels: tuple[str, ...],
) -> None:
    unknown_variants = [variant for variant in variants if variant not in VARIANT_LABELS]
    unknown_kernels = [kernel for kernel in kernels if kernel not in KERNEL_LABELS]
    if unknown_variants:
        raise ValueError(f"Unknown GPU benchmark variant(s): {', '.join(unknown_variants)}")
    if unknown_kernels:
        raise ValueError(f"Unknown GPU benchmark kernel(s): {', '.join(unknown_kernels)}")


def _validate_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_gpu_benchmark_numbers(
    *,
    max_new_tokens: int,
    warmup_runs: int,
    repeat_runs: int,
) -> None:
    """Validate benchmark loop counts before a GPU run starts."""

    _validate_positive_int("max_new_tokens", max_new_tokens)
    _validate_positive_int("warmup_runs", warmup_runs)
    _validate_positive_int("repeat_runs", repeat_runs)


def _compatible_variant_kernel(*, variant: str, kernel: str) -> bool:
    if kernel == "vllm":
        return variant in VLLM_VARIANTS
    return variant not in {"fp8-dynamic", "fp8-dynamic-kv"}


def _skipped_variant_kernel_reason(*, variant: str, kernel: str) -> str:
    if kernel == "vllm" and variant in TRANSFORMERS_ONLY_VARIANTS:
        return f"{variant} is a Transformers/bitsandbytes benchmark variant, not a vLLM path."
    if variant in {"fp8-dynamic", "fp8-dynamic-kv"} and kernel != "vllm":
        return "FP8 benchmark variants require the vLLM kernel/runtime path."
    return "Unsupported variant/kernel combination."


def _benchmark_combinations(
    *,
    models: tuple[str, ...],
    variants: tuple[str, ...],
    kernels: tuple[str, ...],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    runs: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for model in models:
        for kernel in kernels:
            for variant in variants:
                payload = {"model": model, "variant": variant, "kernel": kernel}
                if _compatible_variant_kernel(variant=variant, kernel=kernel):
                    runs.append(payload)
                else:
                    skipped.append(
                        {
                            **payload,
                            "reason": _skipped_variant_kernel_reason(
                                variant=variant,
                                kernel=kernel,
                            ),
                        }
                    )
    return runs, skipped


def build_gpu_benchmark_plan(
    *,
    models: tuple[str, ...],
    variants: tuple[str, ...],
    kernels: tuple[str, ...],
    prompts: tuple[str, ...],
    max_new_tokens: int,
    warmup_runs: int,
    repeat_runs: int,
    output_json: str,
    report_html: str,
    vllm_max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    vllm_gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
) -> dict[str, Any]:
    """Return a dependency-light description of the intended GPU benchmark."""

    validate_gpu_benchmark_axes(variants=variants, kernels=kernels)
    validate_gpu_benchmark_numbers(
        max_new_tokens=max_new_tokens,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
    )
    _validate_positive_int("vllm_max_model_len", vllm_max_model_len)
    if not 0 < vllm_gpu_memory_utilization <= 1:
        raise ValueError("vllm_gpu_memory_utilization must be between 0 and 1")
    planned_runs, skipped_runs = _benchmark_combinations(
        models=models,
        variants=variants,
        kernels=kernels,
    )
    return {
        "models": list(models),
        "variants": list(variants),
        "kernels": list(kernels),
        "prompts": list(prompts),
        "max_new_tokens": max_new_tokens,
        "warmup_runs": warmup_runs,
        "repeat_runs": repeat_runs,
        "output_json": output_json,
        "report_html": report_html,
        "vllm_max_model_len": vllm_max_model_len,
        "vllm_gpu_memory_utilization": vllm_gpu_memory_utilization,
        "total_runs": len(planned_runs),
        "skipped_runs": skipped_runs,
    }


def format_gpu_benchmark_plan(plan: dict[str, Any]) -> str:
    """Format a dry-run plan for terminal output."""

    lines = [
        "GPU benchmark plan",
        "------------------",
        f"Models:       {', '.join(plan['models'])}",
        f"Variants:     {', '.join(plan['variants'])}",
        f"Kernels:      {', '.join(plan['kernels'])}",
        f"Prompts:      {len(plan['prompts'])}",
        f"New tokens:   {plan['max_new_tokens']}",
        f"Warmup/repeat:{plan['warmup_runs']} / {plan['repeat_runs']}",
        f"vLLM max len:{plan['vllm_max_model_len']}",
        f"Total runs:   {plan['total_runs']}",
        f"Skipped:      {len(plan['skipped_runs'])}",
        f"JSON:         {plan['output_json']}",
        f"HTML report:  {plan['report_html']}",
        "",
        "This command downloads models if they are not already cached.",
    ]
    return "\n".join(lines)


def _module_version(name: str) -> str | None:
    if not installed(name):
        return None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def collect_gpu_environment() -> dict[str, Any]:
    """Collect runtime details for a benchmark result file."""

    env: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            module: _module_version(module)
            for module in (
                "torch",
                "transformers",
                "accelerate",
                "bitsandbytes",
                "llmcompressor",
                "vllm",
                "lm_eval",
            )
        },
    }

    try:
        completed = subprocess.run(
            ["nvidia-smi"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        env["nvidia_smi"] = {
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        env["nvidia_smi"] = {"error": str(exc)}

    if installed("torch"):
        try:
            import torch

            env["torch"] = {
                "version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
            }
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                props = torch.cuda.get_device_properties(device)
                env["torch"]["device_name"] = torch.cuda.get_device_name(device)
                env["torch"]["compute_capability"] = f"{props.major}.{props.minor}"
                env["torch"]["total_memory_gib"] = props.total_memory / BYTES_PER_GIB
        except Exception as exc:  # pragma: no cover - defensive environment capture
            env["torch"] = {"error": str(exc)}

    return env


def _parse_nvidia_smi_used_memory_gib(stdout: str) -> float | None:
    values: list[float] = []
    for line in stdout.splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            values.append(float(text.split()[0]) / 1024)
        except (TypeError, ValueError):
            continue
    if not values:
        return None
    return values[0]


def _nvidia_smi_used_memory_gib(device_index: int | None = None) -> float | None:
    command = [
        "nvidia-smi",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ]
    if device_index is not None:
        command.insert(1, f"--id={device_index}")

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0 and device_index is not None:
        return _nvidia_smi_used_memory_gib(None)
    if completed.returncode != 0:
        return None
    return _parse_nvidia_smi_used_memory_gib(completed.stdout)


def _parse_vllm_model_memory_gib(log: str) -> float | None:
    """Read the size of the weights from vLLM's line `Model loading took X GiB`."""
    match = re.search(r"Model loading took\s+([\d.]+)\s+GiB", log)
    return float(match.group(1)) if match else None


def _running_in_wsl() -> bool:
    return "microsoft" in platform.release().lower()


def _prepare_vllm_wsl_runtime() -> None:
    if not _running_in_wsl():
        return

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    if not os.environ.get("CC"):
        compiler = shutil.which("gcc") or shutil.which("cc")
        if compiler:
            os.environ["CC"] = compiler


def _attention_implementation(kernel: str) -> str:
    if kernel == "eager":
        return "eager"
    if kernel == "flash-attn-2":
        return "flash_attention_2"
    return "sdpa"


def _attention_kernel(kernel: str):
    """Return a context that forces one PyTorch attention kernel, or leaves the choice open."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if kernel == "sdpa-flash":
        return sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    if kernel == "sdpa-math":
        return sdpa_kernel(SDPBackend.MATH)
    return nullcontext()


def _require_cuda(kernels: tuple[str, ...]) -> None:
    """Stop before the first run if every run would fail."""
    if "vllm" in kernels:
        require("torch", "transformers", "vllm", install="make install-serving")
    else:
        require("torch", "transformers", install="make install-quality")

    import torch

    if not torch.cuda.is_available():
        raise SetupError("PyTorch does not see an NVIDIA GPU, so nothing can be measured.")


def _clear_cuda() -> None:
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _stop_server(proc: subprocess.Popen) -> None:
    """Stop only the server and workers started in its private session."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            proc.wait(timeout=5)
            return
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                proc.wait(timeout=5)
                return
        else:
            proc.kill()
        proc.wait(timeout=5)


def _model_input_device(model: Any):
    for parameter in model.parameters():
        return parameter.device
    raise RuntimeError("Model does not expose any parameters.")


def _load_model_and_tokenizer(
    *,
    model_name: str,
    variant: str,
    kernel: str,
    trust_remote_code: bool,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = revision_for(model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=revision, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "attn_implementation": _attention_implementation(kernel),
        "trust_remote_code": trust_remote_code,
    }

    if variant in {"bf16", "fp16"}:
        dtype = torch.bfloat16 if variant == "bf16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=dtype, **kwargs
        )
        model.to("cuda")
        model.eval()
        return model, tokenizer

    if variant.startswith("bnb-"):
        if not installed("bitsandbytes"):
            raise RuntimeError("bitsandbytes is not installed.")
        from transformers import BitsAndBytesConfig

        if variant == "bnb-int8":
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        elif variant == "bnb-nf4":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:  # pragma: no cover - protected by validation
            raise ValueError(f"Unsupported bitsandbytes variant: {variant}")

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            device_map={"": 0},
            quantization_config=quantization_config,
            **kwargs,
        )
        model.eval()
        return model, tokenizer

    raise ValueError(f"Unsupported benchmark variant: {variant}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _vllm_command(
    *,
    model_name: str,
    variant: str,
    port: int,
    trust_remote_code: bool,
    max_model_len: int,
    gpu_memory_utilization: float,
    enforce_eager: bool,
) -> list[str]:
    command = [sys.executable, "-m", "vllm.entrypoints.openai.api_server"]
    command += ["--model", model_name]
    command += ["--dtype", "float16" if variant == "fp16" else "bfloat16"]
    command += ["--max-model-len", str(max_model_len)]
    command += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
    command += ["--host", "127.0.0.1", "--port", str(port)]
    if revision := revision_for(model_name):
        command += ["--revision", revision]
    if trust_remote_code:
        command.append("--trust-remote-code")
    if enforce_eager:
        command.append("--enforce-eager")
    if variant.startswith("fp8"):
        # vLLM converts the original 16-bit weights while it loads them.
        command.append("--quantization=fp8_per_block")
    if variant == "fp8-dynamic-kv":
        command.append("--kv-cache-dtype=fp8")
    return command


def _wait_for_vllm(process: subprocess.Popen, port: int, log_path: Path) -> None:
    """Wait until the server answers. Loading can include a download, so wait up to two hours."""
    started = time.monotonic()
    next_message = 30
    while (waited := time.monotonic() - started) < 7200:
        if process.poll() is not None:
            log = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                f"vLLM stopped with exit code {process.returncode}. The end of its log:\n"
                f"{log[-4000:]}"
            )
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            time.sleep(2)
        if waited > next_message:
            print(f"  Waiting for vLLM, {waited:.0f} s", flush=True)
            next_message += 30
    raise RuntimeError("vLLM did not answer within two hours")


@contextmanager
def _vllm_server(command: list[str], *, port: int, log_path: Path):
    """Run vLLM while the block runs."""
    with log_path.open("w", encoding="utf-8") as log_file:
        # Its own session, so that the cleanup cannot stop other programs on the GPU.
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            _wait_for_vllm(process, port, log_path)
            yield
        finally:
            _stop_server(process)


def _ask_vllm(
    *, port: int, model_name: str, prompts: tuple[str, ...], max_new_tokens: int
) -> tuple[int, int, str]:
    """Send all prompts in one request. Return the tokens in, the tokens out and the first text."""
    payload = {
        "model": model_name,
        "prompt": list(prompts),
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read())
    usage = body["usage"]
    return usage["prompt_tokens"], usage["completion_tokens"], body["choices"][0]["text"]


def _run_vllm_benchmark(
    *,
    model_name: str,
    variant: str,
    prompts: tuple[str, ...],
    max_new_tokens: int,
    warmup_runs: int,
    repeat_runs: int,
    trust_remote_code: bool,
    vllm_max_model_len: int,
    vllm_gpu_memory_utilization: float,
    vllm_enforce_eager: bool,
) -> GPUBenchmarkRun:
    """Start a vLLM server for one variant, measure it and stop it."""
    _prepare_vllm_wsl_runtime()
    _clear_cuda()

    import torch

    device = torch.cuda.current_device()
    used_before = _nvidia_smi_used_memory_gib(device)
    port = _find_free_port()
    command = _vllm_command(
        model_name=model_name,
        variant=variant,
        port=port,
        trust_remote_code=trust_remote_code,
        max_model_len=vllm_max_model_len,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        enforce_eager=vllm_enforce_eager,
    )
    print(f"  Starting vLLM for {model_name}, {variant}, on port {port}", flush=True)
    used: list[float | None] = []
    durations: list[float] = []
    input_tokens = generated_tokens = 0
    text = ""
    with tempfile.TemporaryDirectory(prefix="model-compression-vllm-") as folder:
        log_path = Path(folder) / "vllm.log"
        started = time.perf_counter()
        with _vllm_server(command, port=port, log_path=log_path):
            load_seconds = time.perf_counter() - started
            used.append(_nvidia_smi_used_memory_gib(device))
            for number in range(warmup_runs + repeat_runs):
                started = time.perf_counter()
                input_tokens, generated_tokens, text = _ask_vllm(
                    port=port, model_name=model_name, prompts=prompts, max_new_tokens=max_new_tokens
                )
                if number >= warmup_runs:
                    durations.append(time.perf_counter() - started)
                used.append(_nvidia_smi_used_memory_gib(device))
        log = log_path.read_text(encoding="utf-8", errors="replace")
    _clear_cuda()

    peak = max((value for value in used if value is not None), default=None)
    more_memory = None
    if peak is not None and used_before is not None and peak > used_before:
        more_memory = peak - used_before
    mean_seconds = sum(durations) / len(durations)
    return GPUBenchmarkRun(
        model=model_name,
        variant=variant,
        variant_label=VARIANT_LABELS[variant],
        kernel="vllm",
        kernel_label=KERNEL_LABELS["vllm"],
        status="ok",
        load_seconds=load_seconds,
        generation_seconds_mean=mean_seconds,
        generation_seconds_min=min(durations),
        generated_tokens_per_second=generated_tokens / mean_seconds,
        input_tokens=input_tokens,
        generated_tokens=generated_tokens,
        model_memory_gib=_parse_vllm_model_memory_gib(log),
        gpu_memory_delta_gib=more_memory,
        response_preview=text[:400],
    )


def _generate_once(
    *,
    model: Any,
    tokenizer: Any,
    prompts: tuple[str, ...],
    max_new_tokens: int,
) -> tuple[int, int, str]:
    import torch

    device = _model_input_device(model)
    encoded = tokenizer(list(prompts), return_tensors="pt", padding=True).to(device)
    input_tokens = int(encoded["attention_mask"].sum().item())
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated_tokens = int((output.shape[-1] - encoded["input_ids"].shape[-1]) * len(prompts))
    preview_tokens = output[0][encoded["input_ids"].shape[-1] :]
    response_preview = tokenizer.decode(preview_tokens, skip_special_tokens=True)
    return input_tokens, generated_tokens, response_preview[:400]


def run_single_gpu_benchmark(
    *,
    model_name: str,
    variant: str,
    kernel: str,
    prompts: tuple[str, ...],
    max_new_tokens: int,
    warmup_runs: int,
    repeat_runs: int,
    trust_remote_code: bool = False,
    vllm_max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    vllm_gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
    vllm_enforce_eager: bool = False,
) -> GPUBenchmarkRun:
    """Run one model/variant/kernel benchmark and return a structured result."""

    validate_gpu_benchmark_axes(variants=(variant,), kernels=(kernel,))
    validate_gpu_benchmark_numbers(
        max_new_tokens=max_new_tokens,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
    )

    label = GPUBenchmarkRun(
        model=model_name,
        variant=variant,
        variant_label=VARIANT_LABELS[variant],
        kernel=kernel,
        kernel_label=KERNEL_LABELS[kernel],
        status="failed",
    )
    try:
        if not _compatible_variant_kernel(variant=variant, kernel=kernel):
            return GPUBenchmarkRun(
                **{
                    **asdict(label),
                    "status": "skipped",
                    "error": _skipped_variant_kernel_reason(variant=variant, kernel=kernel),
                }
            )
        if kernel == "vllm":
            return _run_vllm_benchmark(
                model_name=model_name,
                variant=variant,
                prompts=prompts,
                max_new_tokens=max_new_tokens,
                warmup_runs=warmup_runs,
                repeat_runs=repeat_runs,
                trust_remote_code=trust_remote_code,
                vllm_max_model_len=vllm_max_model_len,
                vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
                vllm_enforce_eager=vllm_enforce_eager,
            )

        import torch

        _clear_cuda()
        with _attention_kernel(kernel):
            load_start = time.perf_counter()
            model, tokenizer = _load_model_and_tokenizer(
                model_name=model_name,
                variant=variant,
                kernel=kernel,
                trust_remote_code=trust_remote_code,
            )
            torch.cuda.synchronize()
            load_seconds = time.perf_counter() - load_start

            model_memory_gib = None
            if hasattr(model, "get_memory_footprint"):
                model_memory_gib = float(model.get_memory_footprint()) / BYTES_PER_GIB

            for _ in range(warmup_runs):
                _generate_once(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                )
                torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            durations: list[float] = []
            input_tokens = 0
            generated_tokens = 0
            response_preview = ""
            for _ in range(repeat_runs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                input_tokens, generated_tokens, response_preview = _generate_once(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    max_new_tokens=max_new_tokens,
                )
                torch.cuda.synchronize()
                durations.append(time.perf_counter() - start)

            peak_allocated_gib = torch.cuda.max_memory_allocated() / BYTES_PER_GIB
            peak_reserved_gib = torch.cuda.max_memory_reserved() / BYTES_PER_GIB

        del model, tokenizer
        _clear_cuda()

        mean_seconds = sum(durations) / len(durations)
        return GPUBenchmarkRun(
            model=model_name,
            variant=variant,
            variant_label=VARIANT_LABELS[variant],
            kernel=kernel,
            kernel_label=KERNEL_LABELS[kernel],
            status="ok",
            load_seconds=load_seconds,
            generation_seconds_mean=mean_seconds,
            generation_seconds_min=min(durations),
            generated_tokens_per_second=generated_tokens / mean_seconds,
            input_tokens=input_tokens,
            generated_tokens=generated_tokens,
            model_memory_gib=model_memory_gib,
            peak_allocated_gib=peak_allocated_gib,
            peak_reserved_gib=peak_reserved_gib,
            response_preview=response_preview,
        )
    except Exception as exc:  # pragma: no cover - exercised by real GPU runs
        _clear_cuda()
        return GPUBenchmarkRun(
            **{
                **asdict(label),
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}",
            }
        )


def _memory_basis_gib(run: GPUBenchmarkRun) -> float | None:
    if run.model_memory_gib and run.model_memory_gib > 0:
        return run.model_memory_gib
    if run.peak_allocated_gib and run.peak_allocated_gib > 0:
        return run.peak_allocated_gib
    if run.gpu_memory_delta_gib and run.gpu_memory_delta_gib > 0:
        return run.gpu_memory_delta_gib
    return None


def _apply_compression_ratios(runs: list[GPUBenchmarkRun]) -> list[GPUBenchmarkRun]:
    baselines: dict[tuple[str, str], float] = {}
    for run in runs:
        baseline = _memory_basis_gib(run)
        if run.status == "ok" and run.variant == "bf16" and baseline:
            baselines[(run.model, run.kernel)] = baseline

    updated = []
    for run in runs:
        ratio = None
        baseline = baselines.get((run.model, run.kernel))
        current = _memory_basis_gib(run)
        if baseline and current:
            ratio = baseline / current
        updated.append(
            GPUBenchmarkRun(
                **{
                    **asdict(run),
                    "compression_ratio_vs_bf16": ratio,
                }
            )
        )
    return updated


def _result_payload(
    *,
    environment: dict[str, Any],
    config: dict[str, Any],
    runs: list[GPUBenchmarkRun],
) -> dict[str, Any]:
    return {
        "environment": environment,
        "config": config,
        "runs": [asdict(run) for run in runs],
        "summary": summarize_gpu_benchmark_results(runs),
    }


def write_gpu_benchmark_json(payload: dict[str, Any], output_json: str) -> None:
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_gpu_benchmarks(
    *,
    models: tuple[str, ...],
    variants: tuple[str, ...],
    kernels: tuple[str, ...],
    prompts: tuple[str, ...],
    max_new_tokens: int,
    warmup_runs: int,
    repeat_runs: int,
    output_json: str,
    report_html: str,
    trust_remote_code: bool = False,
    fail_fast: bool = False,
    vllm_max_model_len: int = DEFAULT_VLLM_MAX_MODEL_LEN,
    vllm_gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
    vllm_enforce_eager: bool = False,
) -> dict[str, Any]:
    """Run all GPU benchmarks, writing JSON and HTML progress as each run finishes."""

    config = build_gpu_benchmark_plan(
        models=models,
        variants=variants,
        kernels=kernels,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        warmup_runs=warmup_runs,
        repeat_runs=repeat_runs,
        output_json=output_json,
        report_html=report_html,
        vllm_max_model_len=vllm_max_model_len,
        vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
    )
    _require_cuda(kernels)
    environment = collect_gpu_environment()
    runs: list[GPUBenchmarkRun] = []
    planned_runs, skipped_runs = _benchmark_combinations(
        models=models,
        variants=variants,
        kernels=kernels,
    )

    for skipped in skipped_runs:
        runs.append(
            GPUBenchmarkRun(
                model=skipped["model"],
                variant=skipped["variant"],
                variant_label=VARIANT_LABELS[skipped["variant"]],
                kernel=skipped["kernel"],
                kernel_label=KERNEL_LABELS[skipped["kernel"]],
                status="skipped",
                error=skipped["reason"],
            )
        )

    for planned in planned_runs:
        run = run_single_gpu_benchmark(
            model_name=planned["model"],
            variant=planned["variant"],
            kernel=planned["kernel"],
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            warmup_runs=warmup_runs,
            repeat_runs=repeat_runs,
            trust_remote_code=trust_remote_code,
            vllm_max_model_len=vllm_max_model_len,
            vllm_gpu_memory_utilization=vllm_gpu_memory_utilization,
            vllm_enforce_eager=vllm_enforce_eager,
        )
        runs.append(run)
        runs = _apply_compression_ratios(runs)
        payload = _result_payload(environment=environment, config=config, runs=runs)
        write_gpu_benchmark_json(payload, output_json)
        write_gpu_benchmark_report(payload, report_html)
        if fail_fast and run.status not in {"ok", "skipped"}:
            return payload

    payload = _result_payload(environment=environment, config=config, runs=runs)
    write_gpu_benchmark_json(payload, output_json)
    write_gpu_benchmark_report(payload, report_html)
    return payload


def _summary_run(run: GPUBenchmarkRun | None) -> dict[str, Any] | None:
    if run is None:
        return None
    payload = asdict(run)
    payload["memory_basis_gib"] = _memory_basis_gib(run)
    return payload


def summarize_gpu_benchmark_results(runs: list[GPUBenchmarkRun]) -> dict[str, Any]:
    ok_runs = [run for run in runs if run.status == "ok"]
    skipped_runs = [run for run in runs if run.status == "skipped"]
    failed_runs = [run for run in runs if run.status not in {"ok", "skipped"}]
    fastest = max(
        ok_runs,
        key=lambda run: run.generated_tokens_per_second or 0,
        default=None,
    )
    lowest_memory = min(
        (run for run in ok_runs if _memory_basis_gib(run)),
        key=lambda run: _memory_basis_gib(run) or float("inf"),
        default=None,
    )
    best_compression = max(
        (run for run in ok_runs if run.compression_ratio_vs_bf16 is not None),
        key=lambda run: run.compression_ratio_vs_bf16 or 0,
        default=None,
    )
    return {
        "total_runs": len(runs),
        "ok_runs": len(ok_runs),
        "skipped_runs": len(skipped_runs),
        "failed_runs": len(failed_runs),
        "fastest": _summary_run(fastest),
        "lowest_memory": _summary_run(lowest_memory),
        "best_compression": _summary_run(best_compression),
    }


def format_gpu_benchmark_summary(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "GPU benchmark summary",
        "---------------------",
        "Runs:       "
        f"{summary['ok_runs']} ok / {summary['skipped_runs']} skipped / "
        f"{summary['failed_runs']} failed",
    ]
    fastest = summary.get("fastest")
    if fastest:
        lines.append(
            "Fastest:    "
            f"{fastest['model']} {fastest['variant']} {fastest['kernel']} "
            f"at {fastest['generated_tokens_per_second']:.2f} tok/s"
        )
    lowest = summary.get("lowest_memory")
    if lowest:
        memory_gib = lowest.get("memory_basis_gib") or lowest.get("peak_allocated_gib")
        if memory_gib:
            lines.append(
                "Lowest mem: "
                f"{lowest['model']} {lowest['variant']} {lowest['kernel']} "
                f"at {memory_gib:.2f} GiB"
            )
    best = summary.get("best_compression")
    if best and best.get("compression_ratio_vs_bf16"):
        lines.append(
            "Best comp:  "
            f"{best['model']} {best['variant']} {best['kernel']} "
            f"at {best['compression_ratio_vs_bf16']:.2f}x vs BF16"
        )
    lines.append(f"JSON:       {payload['config']['output_json']}")
    lines.append(f"Report:     {payload['config']['report_html']}")
    return "\n".join(lines)
