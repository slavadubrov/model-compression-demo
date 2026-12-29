"""The commands of the tool."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from .benchmarks import (
    build_benchmark_plan,
    format_benchmark_plan,
    parse_algorithm_list,
    write_benchmark_plan_json,
)
from .catalog import ALGORITHMS, ARCH_TO_COMPUTE_CAPABILITY, GPU_INSTANCES, SCHEMES
from .evals import (
    CHECKS_BY_MODE,
    DEFAULT_LM_EVAL_LIMIT,
    DEFAULT_LM_EVAL_TASK,
    DEFAULT_MAX_PERPLEXITY_DELTA_PCT,
    DEFAULT_MAX_TASK_REGRESSION,
    DEFAULT_PROMPTS,
    QualityGateError,
    build_quality_eval_plan,
    format_quality_eval_plan,
    run_quality_eval,
)
from .gpu_benchmarks import (
    DEFAULT_GPU_BENCHMARK_KERNELS,
    DEFAULT_GPU_BENCHMARK_MODELS,
    DEFAULT_GPU_BENCHMARK_PROMPTS,
    DEFAULT_GPU_BENCHMARK_VARIANTS,
    DEFAULT_VLLM_GPU_MEMORY_UTILIZATION,
    DEFAULT_VLLM_MAX_MODEL_LEN,
    build_gpu_benchmark_plan,
    format_gpu_benchmark_plan,
    format_gpu_benchmark_summary,
    parse_csv,
    run_gpu_benchmarks,
)
from .model_specs import (
    MODEL_PRESETS,
    ModelArchitecture,
    architecture_from_hf_config,
    generic_architecture,
)
from .packages import SetupError, installed
from .planner import (
    GOALS,
    average_weight_bits,
    build_plan,
    estimate_serving_memory,
    requests_that_fit,
    select_algorithm,
)
from .recipes import (
    build_vllm_serve_command,
    default_output_dir,
    describe_quantization,
    recipe_snippet,
    run_llmcompressor_quantization,
)
from .revisions import WIKITEXT


@contextmanager
def _usage_errors():
    """Turn a wrong setting into one line and exit code 2."""
    try:
        yield
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


def _gib(value: float) -> str:
    return f"{value:.2f} GiB"


# estimate and plan


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-preset", choices=sorted(MODEL_PRESETS))
    parser.add_argument("--hf-config", help="a local config.json from Hugging Face")
    parser.add_argument("--params-b", type=float, help="number of parameters in billions")
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument(
        "--kv-head-ratio",
        type=float,
        default=1.0,
        help="key and value heads x head size / hidden size",
    )
    parser.add_argument("--context", type=int, default=4096, help="tokens of one request")
    parser.add_argument("--concurrency", type=int, default=1, help="requests at the same time")
    parser.add_argument("--kv-cache-bits", type=float, default=16)


def _model(args: argparse.Namespace) -> ModelArchitecture:
    if args.hf_config:
        model = architecture_from_hf_config(args.hf_config)
    elif args.model_preset:
        model = MODEL_PRESETS[args.model_preset]
    else:
        model = generic_architecture(
            layers=args.layers, hidden_size=args.hidden_size, kv_head_ratio=args.kv_head_ratio
        )
    if args.params_b is not None:
        model = replace(model, params_b=args.params_b)
    if model.params_b is None:
        raise ValueError("Pass --params-b or a --model-preset.")
    return model


def _print_model(model: ModelArchitecture) -> None:
    print(f"Model:            {model.name} ({model.source})")
    print(
        f"Parameters:       {model.params_b:.2f} billion, "
        f"{model.quantized_share:.1%} in the layers that are compressed"
    )
    print(
        f"Layers:           {model.layers}, hidden size {model.hidden_size}, "
        f"KV ratio {model.kv_head_ratio:.3f}"
    )
    for note in model.notes:
        print(f"Note:             {note}")


def _run_estimate(args: argparse.Namespace) -> int:
    with _usage_errors():
        model = _model(args)
        estimate = estimate_serving_memory(
            model,
            args.scheme,
            context_tokens=args.context,
            concurrency=args.concurrency,
            kv_cache_bits=args.kv_cache_bits,
        )
        fitting = None
        if args.gpu_gib is not None:
            fitting = requests_that_fit(
                model,
                args.scheme,
                gpu_gib=args.gpu_gib,
                context_tokens=args.context,
                kv_cache_bits=args.kv_cache_bits,
            )
    if args.json:
        print(json.dumps({**asdict(estimate), "requests_that_fit": fitting}, indent=2))
        return 0
    _print_model(model)
    print(f"Scheme:           {args.scheme}")
    print(f"Weights:          {_gib(estimate.weight_gib)}")
    print(f"KV cache:         {_gib(estimate.kv_cache_gib)}")
    print(f"Runtime overhead: {_gib(estimate.runtime_overhead_gib)}")
    print(f"Safety buffer:    {_gib(estimate.safety_buffer_gib)}")
    print(f"Total target:     {_gib(estimate.total_gib)}")
    if fitting is not None:
        print(f"Requests in {args.gpu_gib:g} GiB: {fitting}, each with {args.context} tokens")
    return 0


def _run_plan(args: argparse.Namespace) -> int:
    with _usage_errors():
        model = _model(args)
        algorithm_key = args.algorithm or select_algorithm(goal=args.goal, hardware=args.hardware)
        plan = build_plan(
            model,
            algorithm_key,
            context_tokens=args.context,
            concurrency=args.concurrency,
            kv_cache_bits=args.kv_cache_bits,
        )
    algorithm = ALGORITHMS[algorithm_key]
    scheme = SCHEMES[plan.scheme_key]
    _print_model(model)
    print(f"Recipe:           {algorithm_key}, {algorithm.name}")
    print(f"To compress it:   {_gib(plan.compression_memory.gpu_gib)} on the GPU,", end=" ")
    print(f"{_gib(plan.compression_memory.cpu_gib)} of CPU memory")
    print(f"To serve it:      {_gib(plan.serving_memory.total_gib)} on the GPU")
    if ARCH_TO_COMPUTE_CAPABILITY[args.hardware] < scheme.min_compute_capability:
        print(
            f"Warning:          {scheme.label} needs compute capability "
            f"{scheme.min_compute_capability} or newer, {args.hardware} has "
            f"{ARCH_TO_COMPUTE_CAPABILITY[args.hardware]}"
        )
    print("Smallest GPUs with this memory:")
    for choice in plan.recommendations:
        gpu = choice.instance
        print(f"  - {gpu.name} ({gpu.cloud_examples}): {choice.reason}")
    return 0


# recipe, quantize and serve-command


def _run_recipe(args: argparse.Namespace) -> int:
    print(recipe_snippet(args.algorithm), end="")
    return 0


def _run_quantize(args: argparse.Namespace) -> int:
    if args.calibration_file and args.algorithm != "gptq-w4a16":
        with _usage_errors():
            raise ValueError(f"{args.algorithm} reads no text, so --calibration-file has no effect")
    settings = {
        "algorithm_key": args.algorithm,
        "model": args.model,
        "output_dir": args.output_dir
        or default_output_dir(model=args.model, algorithm_key=args.algorithm),
        "dataset": args.dataset,
        "dataset_config_name": args.dataset_config_name,
        "calibration_file": args.calibration_file,
        "text_column": args.text_column,
        "num_calibration_samples": args.num_calibration_samples,
        "max_seq_length": args.max_seq_length,
    }
    if args.dry_run:
        print(describe_quantization(**settings))
    else:
        run_llmcompressor_quantization(**settings)
    return 0


def _run_serve_command(args: argparse.Namespace) -> int:
    fp8 = args.algorithm == "fp8-dynamic"
    print(
        build_vllm_serve_command(
            model_path=args.model_path
            or default_output_dir(model="Qwen/Qwen3-8B", algorithm_key=args.algorithm),
            max_model_len=args.max_model_len or (32768 if fp8 else 4096),
            tensor_parallel_size=args.tensor_parallel_size,
            port=args.port,
            fp8_kv_cache=args.fp8_kv_cache,
            enable_prefix_caching=args.enable_prefix_caching,
        )
    )
    return 0


# quality-eval


def _run_quality_eval(args: argparse.Namespace) -> int:
    with _usage_errors():
        plan = build_quality_eval_plan(
            base_model=args.base_model,
            compressed_model=args.compressed_model,
            mode=args.mode,
            prompts=tuple(args.prompt) or DEFAULT_PROMPTS,
            max_new_tokens=args.max_new_tokens,
            dataset=args.dataset,
            dataset_config_name=args.dataset_config_name,
            dataset_split=args.dataset_split,
            max_tokens=args.max_tokens,
            stride=args.stride,
            max_perplexity_delta_pct=args.max_perplexity_delta_pct,
            long_context_tokens=args.long_context_tokens,
            require_long_context_anchor=args.require_long_context_anchor,
            lm_eval_task=args.lm_eval_task,
            lm_eval_limit=args.lm_eval_limit,
            max_task_regression=args.max_task_regression,
            output_json=args.output_json,
        )
    if args.dry_run:
        print(format_quality_eval_plan(plan))
        return 0
    try:
        results = run_quality_eval(plan)
    except QualityGateError as error:
        print(json.dumps(error.results, indent=2, sort_keys=True))
        return 2
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


# benchmark-plan and gpu-benchmark


def _run_benchmark_plan(args: argparse.Namespace) -> int:
    with _usage_errors():
        algorithm_keys = parse_algorithm_list(args.algorithms)
    plan = build_benchmark_plan(
        model=args.model,
        algorithm_keys=algorithm_keys,
        dataset_name=args.dataset_name,
        num_prompts=args.num_prompts,
        input_len=args.input_len,
        output_len=args.output_len,
        max_model_len=args.max_model_len,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
        port=args.port,
    )
    if args.output_json:
        write_benchmark_plan_json(plan, args.output_json)
    print(plan.to_json() if args.output_json else format_benchmark_plan(plan).rstrip())
    return 0


def _run_gpu_benchmark(args: argparse.Namespace) -> int:
    with _usage_errors():
        settings = {
            "models": parse_csv(args.models),
            "variants": parse_csv(args.variants),
            "kernels": parse_csv(args.kernels),
            "prompts": tuple(args.prompt) or DEFAULT_GPU_BENCHMARK_PROMPTS,
            "max_new_tokens": args.max_new_tokens,
            "warmup_runs": args.warmup_runs,
            "repeat_runs": args.repeat_runs,
            "output_json": args.output_json,
            "report_html": args.report_html,
            "vllm_max_model_len": args.vllm_max_model_len,
            "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        }
        plan = build_gpu_benchmark_plan(**settings)
    if args.dry_run:
        print(format_gpu_benchmark_plan(plan))
        return 0
    payload = run_gpu_benchmarks(
        **settings,
        trust_remote_code=args.trust_remote_code,
        fail_fast=args.fail_fast,
        vllm_enforce_eager=args.vllm_enforce_eager,
    )
    print(format_gpu_benchmark_summary(payload))
    return 0 if payload["summary"]["ok_runs"] else 1


# lists and small helpers


def _run_list_algorithms(_args: argparse.Namespace) -> int:
    print("Recipe       Weights  Calibration text             Best for")
    for algorithm in ALGORITHMS.values():
        bits = SCHEMES[algorithm.scheme_key].weight_bits
        print(f"{algorithm.key:12} {bits:g} bits   {algorithm.calibration:28} {algorithm.best_for}")
    return 0


def _run_list_schemes(_args: argparse.Namespace) -> int:
    share = MODEL_PRESETS["qwen3-8b"].quantized_share
    print("Scheme       Weights  Average in Qwen3-8B  Compute capability")
    for scheme in SCHEMES.values():
        average = average_weight_bits(scheme.key, share)
        print(
            f"{scheme.key:12} {scheme.weight_bits:2g} bits  {average:5.2f} bits           "
            f"{scheme.min_compute_capability} or newer"
        )
    return 0


def _folder_size(path: Path) -> int:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _run_compare_size(args: argparse.Namespace) -> int:
    with _usage_errors():
        base = _folder_size(Path(args.base_dir))
        compressed = _folder_size(Path(args.compressed_dir))
    reduction = 0.0 if base == 0 else (1 - compressed / base) * 100
    print(f"Base:       {base / 1024**3:.3f} GiB")
    print(f"Compressed: {compressed / 1024**3:.3f} GiB")
    print(f"Reduction:  {reduction:.1f}%")
    return 0


def _module_status(name: str) -> str:
    if not installed(name):
        return "missing"
    try:
        importlib.import_module(name)
    except Exception as error:  # an optional package can fail in many ways
        return f"cannot be imported: {type(error).__name__}"
    return "ok"


def _run_env(_args: argparse.Namespace) -> int:
    for name in (
        "torch",
        "transformers",
        "datasets",
        "llmcompressor",
        "compressed_tensors",
        "lm_eval",
        "bitsandbytes",
        "vllm",
    ):
        print(f"{name:20} {_module_status(name)}")
    print("\nGPUs that `plan` knows:")
    for gpu in GPU_INSTANCES:
        print(f"{gpu.name:20} {gpu.memory_gib:4g} GiB  compute capability {gpu.compute_capability}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate, compress, serve and check a quantized LLM."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    estimate = commands.add_parser("estimate", help="how much memory a model needs")
    _add_model_options(estimate)
    estimate.add_argument("--scheme", choices=sorted(SCHEMES), default="w4a16")
    estimate.add_argument("--gpu-gib", type=float, help="count the requests that fit on this GPU")
    estimate.add_argument("--json", action="store_true")
    estimate.set_defaults(run=_run_estimate)

    plan = commands.add_parser("plan", help="choose a recipe and a GPU")
    _add_model_options(plan)
    plan.add_argument("--goal", choices=GOALS, default="fit-memory")
    plan.add_argument("--hardware", choices=list(ARCH_TO_COMPUTE_CAPABILITY), default="ampere")
    plan.add_argument("--algorithm", choices=sorted(ALGORITHMS), help="skip the choice")
    plan.set_defaults(run=_run_plan)

    recipe = commands.add_parser("recipe", help="print the LLM Compressor code of a recipe")
    recipe.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="gptq-w4a16")
    recipe.set_defaults(run=_run_recipe)

    quantize = commands.add_parser("quantize", help="compress a model")
    quantize.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="gptq-w4a16")
    quantize.add_argument("--model", default="Qwen/Qwen3-8B")
    quantize.add_argument("--output-dir")
    quantize.add_argument("--dataset", default=WIKITEXT)
    quantize.add_argument("--dataset-config-name", default="wikitext-2-raw-v1")
    quantize.add_argument(
        "--calibration-file",
        help="JSONL or text file with texts like your real prompts, used instead of --dataset",
    )
    quantize.add_argument("--text-column", default="text")
    quantize.add_argument("--num-calibration-samples", type=int, default=256)
    quantize.add_argument("--max-seq-length", type=int, default=4096)
    quantize.add_argument("--dry-run", action="store_true")
    quantize.set_defaults(run=_run_quantize)

    serve = commands.add_parser("serve-command", help="print the vLLM command for a checkpoint")
    serve.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="gptq-w4a16")
    serve.add_argument("--model-path")
    serve.add_argument("--max-model-len", type=int)
    serve.add_argument("--tensor-parallel-size", type=int, default=1)
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--fp8-kv-cache", action="store_true")
    serve.add_argument("--enable-prefix-caching", action="store_true")
    serve.set_defaults(run=_run_serve_command)

    quality = commands.add_parser(
        "quality-eval", help="compare a compressed model with the original"
    )
    quality.add_argument("--base-model", required=True)
    quality.add_argument("--compressed-model", required=True)
    quality.add_argument("--mode", choices=list(CHECKS_BY_MODE), default="all")
    quality.add_argument("--prompt", action="append", default=[])
    quality.add_argument("--max-new-tokens", type=int, default=80)
    quality.add_argument("--dataset", default=WIKITEXT, help="text for the perplexity check")
    quality.add_argument("--dataset-config-name", default="wikitext-2-raw-v1")
    quality.add_argument("--dataset-split", default="test")
    quality.add_argument("--max-tokens", type=int, default=5000)
    quality.add_argument("--stride", type=int, default=512)
    quality.add_argument(
        "--max-perplexity-delta-pct", type=float, default=DEFAULT_MAX_PERPLEXITY_DELTA_PCT
    )
    quality.add_argument("--long-context-tokens", type=int, default=4096, help="0 skips the check")
    quality.add_argument(
        "--allow-long-context-anchor-miss",
        dest="require_long_context_anchor",
        action="store_false",
    )
    quality.add_argument("--lm-eval-task", default=DEFAULT_LM_EVAL_TASK)
    quality.add_argument(
        "--lm-eval-limit", type=int, default=DEFAULT_LM_EVAL_LIMIT, help="number of questions"
    )
    quality.add_argument(
        "--max-task-regression",
        type=float,
        default=DEFAULT_MAX_TASK_REGRESSION,
        help="allowed fall of the score; with 50 questions, 0.02 is one question",
    )
    quality.add_argument("--output-json")
    quality.add_argument("--dry-run", action="store_true")
    quality.set_defaults(run=_run_quality_eval)

    benchmark = commands.add_parser(
        "benchmark-plan", help="print the vLLM commands for a speed comparison"
    )
    benchmark.add_argument("--model", default="Qwen/Qwen3-8B")
    benchmark.add_argument(
        "--algorithms", default=",".join(ALGORITHMS), help="recipes, separated by commas"
    )
    benchmark.add_argument("--dataset-name", default="random")
    benchmark.add_argument("--num-prompts", type=int, default=200)
    benchmark.add_argument("--input-len", type=int, default=1024)
    benchmark.add_argument("--output-len", type=int, default=256)
    benchmark.add_argument("--max-model-len", type=int, default=4096)
    benchmark.add_argument("--max-concurrency", type=int, default=10)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--port", type=int, default=8000)
    benchmark.add_argument("--output-json")
    benchmark.set_defaults(run=_run_benchmark_plan)

    gpu = commands.add_parser("gpu-benchmark", help="measure speed and memory on this GPU")
    gpu.add_argument(
        "--models",
        default=",".join(DEFAULT_GPU_BENCHMARK_MODELS),
        help="Hugging Face names or local paths, separated by commas",
    )
    gpu.add_argument(
        "--variants",
        default=",".join(DEFAULT_GPU_BENCHMARK_VARIANTS),
        help="bf16, fp16, bnb-int8, bnb-nf4, fp8-dynamic, fp8-dynamic-kv",
    )
    gpu.add_argument(
        "--kernels",
        default=",".join(DEFAULT_GPU_BENCHMARK_KERNELS),
        help="eager, sdpa, sdpa-flash, sdpa-math, flash-attn-2, vllm",
    )
    gpu.add_argument("--prompt", action="append", default=[])
    gpu.add_argument("--max-new-tokens", type=int, default=64)
    gpu.add_argument("--warmup-runs", type=int, default=1)
    gpu.add_argument("--repeat-runs", type=int, default=3)
    gpu.add_argument("--output-json", default="outputs/gpu-benchmark.json")
    gpu.add_argument("--report-html", default="outputs/gpu-benchmark.html")
    gpu.add_argument("--trust-remote-code", action="store_true")
    gpu.add_argument("--fail-fast", action="store_true")
    gpu.add_argument("--vllm-max-model-len", type=int, default=DEFAULT_VLLM_MAX_MODEL_LEN)
    gpu.add_argument(
        "--vllm-gpu-memory-utilization", type=float, default=DEFAULT_VLLM_GPU_MEMORY_UTILIZATION
    )
    gpu.add_argument("--vllm-enforce-eager", action="store_true")
    gpu.add_argument("--dry-run", action="store_true")
    gpu.set_defaults(run=_run_gpu_benchmark)

    compare = commands.add_parser("compare-size", help="compare the size of two model folders")
    compare.add_argument("--base-dir", required=True)
    compare.add_argument("--compressed-dir", required=True)
    compare.set_defaults(run=_run_compare_size)

    commands.add_parser("list-algorithms", help="list the recipes").set_defaults(
        run=_run_list_algorithms
    )
    commands.add_parser("list-schemes", help="list the number formats").set_defaults(
        run=_run_list_schemes
    )
    commands.add_parser("env", help="show which optional packages are installed").set_defaults(
        run=_run_env
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except SetupError as error:
        print(error, file=sys.stderr)
        return 1
