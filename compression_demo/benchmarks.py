"""Print the vLLM commands that compare the speed of the original and the compressed models."""

from __future__ import annotations

import json
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path

from .catalog import ALGORITHMS
from .recipes import VLLM, build_vllm_serve_command, default_output_dir


@dataclass(frozen=True)
class BenchmarkPlanRow:
    algorithm_key: str
    algorithm_name: str
    model_path: str
    serve_command: str
    bench_command: str
    quality_eval_command: str | None


@dataclass(frozen=True)
class BenchmarkPlan:
    model: str
    dataset_name: str
    num_prompts: int
    input_len: int
    output_len: int
    rows: tuple[BenchmarkPlanRow, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def parse_algorithm_list(value: str) -> tuple[str, ...]:
    keys = tuple(item.strip() for item in value.split(",") if item.strip())
    if not keys:
        raise ValueError("Pass at least one recipe.")
    unknown = [key for key in keys if key not in ALGORITHMS]
    if unknown:
        raise ValueError(f"Unknown recipe: {', '.join(unknown)}")
    return keys


def _bench_command(
    *,
    model: str,
    model_path: str,
    dataset_name: str,
    num_prompts: int,
    input_len: int,
    output_len: int,
    max_concurrency: int,
    seed: int,
    port: int,
) -> str:
    parts = [VLLM, "bench", "serve", "--model", model_path, "--tokenizer", model]
    parts += ["--dataset-name", dataset_name, "--num-prompts", str(num_prompts)]
    if dataset_name == "random":
        parts += ["--random-input-len", str(input_len), "--random-output-len", str(output_len)]
        parts += ["--random-range-ratio", "0"]
    parts += ["--max-concurrency", str(max_concurrency), "--seed", str(seed)]
    if port != 8000:
        parts += ["--port", str(port)]
    return shlex.join(parts)


def _quality_eval_command(*, model: str, model_path: str) -> str:
    parts = ["uv", "run", "python", "demo.py", "quality-eval"]
    return shlex.join([*parts, "--base-model", model, "--compressed-model", model_path])


def build_benchmark_plan(
    *,
    model: str,
    algorithm_keys: tuple[str, ...],
    dataset_name: str,
    num_prompts: int,
    input_len: int,
    output_len: int,
    max_model_len: int,
    max_concurrency: int = 10,
    seed: int = 42,
    port: int = 8000,
) -> BenchmarkPlan:
    """Return one row for the original model and one for each recipe."""
    variants = [("bf16", "Original, 16-bit weights", model)]
    for key in algorithm_keys:
        path = default_output_dir(model=model, algorithm_key=key)
        variants.append((key, ALGORITHMS[key].name, path))
    return BenchmarkPlan(
        model=model,
        dataset_name=dataset_name,
        num_prompts=num_prompts,
        input_len=input_len,
        output_len=output_len,
        rows=tuple(
            BenchmarkPlanRow(
                algorithm_key=key,
                algorithm_name=name,
                model_path=path,
                serve_command=build_vllm_serve_command(
                    model_path=path, max_model_len=max_model_len, port=port
                ),
                bench_command=_bench_command(
                    model=model,
                    model_path=path,
                    dataset_name=dataset_name,
                    num_prompts=num_prompts,
                    input_len=input_len,
                    output_len=output_len,
                    max_concurrency=max_concurrency,
                    seed=seed,
                    port=port,
                ),
                quality_eval_command=None
                if key == "bf16"
                else _quality_eval_command(model=model, model_path=path),
            )
            for key, name, path in variants
        ),
    )


def write_benchmark_plan_json(plan: BenchmarkPlan, output_json: str) -> None:
    path = Path(output_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.to_json() + "\n", encoding="utf-8")


def format_benchmark_plan(plan: BenchmarkPlan) -> str:
    lines = [
        f"Speed comparison for {plan.model}: {plan.num_prompts} {plan.dataset_name} requests, "
        f"{plan.input_len} tokens in, {plan.output_len} tokens out",
        "Run it on the GPU that will serve the model. Start one server at a time.",
    ]
    for row in plan.rows:
        lines += [
            "",
            f"[{row.algorithm_key}] {row.algorithm_name}",
            f"Serve:   {row.serve_command}",
            f"Measure: {row.bench_command}",
        ]
        if row.quality_eval_command:
            lines.append(f"Quality: {row.quality_eval_command}")
    return "\n".join(lines) + "\n"
