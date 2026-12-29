"""Compare a compressed model with the original in four checks.

The large packages are imported only inside the functions that run a model, so the
plan and the verdict work without them.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .packages import installed, require
from .revisions import WIKITEXT, revision_for

INSTALL = "make install-quality"

GENERATION = "generation comparison"
PERPLEXITY = "perplexity comparison"
LONG_CONTEXT = "long-context anchor probe"
TASK_METRICS = "task metrics via lm_eval"
CHECKS_BY_MODE = {
    "all": (GENERATION, PERPLEXITY, LONG_CONTEXT, TASK_METRICS),
    "generation": (GENERATION,),
    "perplexity": (PERPLEXITY,),
    "long-context": (LONG_CONTEXT,),
    "lm-eval": (TASK_METRICS,),
}

DEFAULT_PROMPTS = (
    "Machine learning is a branch of",
    "Explain model quantization to an infrastructure engineer in two sentences.",
    "Summarize why KV cache memory matters for long-context LLM serving.",
)
HIDDEN_SENTENCE = "compressed models must preserve long-context retrieval"
DEFAULT_LM_EVAL_TASK = "hellaswag"
DEFAULT_LM_EVAL_LIMIT = 50
DEFAULT_MAX_PERPLEXITY_DELTA_PCT = 5.0
DEFAULT_MAX_TASK_REGRESSION = 0.02
# The first of these that a task reports is its score.
SCORE_NAMES = ("acc_norm,none", "acc,none", "exact_match,none", "f1,none")


class QualityGateError(RuntimeError):
    """The compressed model is worse than the limits allow."""

    def __init__(self, message: str, results: dict[str, Any]) -> None:
        super().__init__(message)
        self.results = results


@dataclass(frozen=True)
class QualityEvalPlan:
    base_model: str
    compressed_model: str
    mode: str = "all"
    checks: tuple[str, ...] = ()
    prompts: tuple[str, ...] = DEFAULT_PROMPTS
    max_new_tokens: int = 80
    dataset: str = WIKITEXT
    dataset_config_name: str = "wikitext-2-raw-v1"
    dataset_split: str = "test"
    max_tokens: int = 5000
    stride: int = 512
    max_perplexity_delta_pct: float | None = DEFAULT_MAX_PERPLEXITY_DELTA_PCT
    long_context_tokens: int = 4096
    require_long_context_anchor: bool = True
    lm_eval_task: str = DEFAULT_LM_EVAL_TASK
    lm_eval_limit: int | None = DEFAULT_LM_EVAL_LIMIT
    max_task_regression: float | None = DEFAULT_MAX_TASK_REGRESSION
    output_json: str | None = None

    @property
    def required_modules(self) -> tuple[str, ...]:
        modules = {"accelerate", "compressed_tensors", "torch", "transformers"}
        if PERPLEXITY in self.checks:
            modules.add("datasets")
        if TASK_METRICS in self.checks:
            modules.add("lm_eval")
        return tuple(sorted(modules))


def build_quality_eval_plan(**settings: Any) -> QualityEvalPlan:
    """Check the settings and choose the checks for the mode."""
    plan = QualityEvalPlan(**settings)
    if plan.mode not in CHECKS_BY_MODE:
        raise ValueError(f"mode must be one of: {', '.join(CHECKS_BY_MODE)}")
    for name in ("max_new_tokens", "max_tokens", "stride", "lm_eval_limit"):
        value = getattr(plan, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("long_context_tokens", "max_perplexity_delta_pct", "max_task_regression"):
        value = getattr(plan, name)
        if value is not None and value < 0:
            raise ValueError(f"{name} must be zero or greater")

    checks = CHECKS_BY_MODE[plan.mode]
    if plan.long_context_tokens == 0:
        checks = tuple(check for check in checks if check != LONG_CONTEXT)
    return replace(plan, checks=checks)


def format_quality_eval_plan(plan: QualityEvalPlan) -> str:
    def limit(value: float | None, unit: str = "") -> str:
        return "none" if value is None else f"{value}{unit}"

    details = {
        GENERATION: f"{len(plan.prompts)} prompts, no limit, read the answers yourself",
        PERPLEXITY: f"{plan.dataset} / {plan.dataset_config_name} / {plan.dataset_split}, "
        f"may rise by {limit(plan.max_perplexity_delta_pct, '%')}",
        LONG_CONTEXT: f"{plan.long_context_tokens} tokens, the compressed model "
        f"{'must' if plan.require_long_context_anchor else 'may fail to'} find the sentence",
        TASK_METRICS: f"{plan.lm_eval_task}, {plan.lm_eval_limit or 'all'} questions, "
        f"score may fall by {limit(plan.max_task_regression)}",
    }
    lines = [
        "Quality evaluation plan",
        "-----------------------",
        f"Base model:       {plan.base_model}",
        f"Compressed model: {plan.compressed_model}",
        f"Output JSON:      {plan.output_json or '(printed only)'}",
        "Checks:",
        *(f"  - {check}: {details[check]}" for check in plan.checks),
    ]
    missing = [name for name in plan.required_modules if not installed(name)]
    if missing:
        lines += [f"Missing packages: {', '.join(missing)}", f"Install with:     {INSTALL}"]
    return "\n".join(lines)


def _generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def calculate_perplexity(
    model, tokenizer, texts: list[str], *, max_tokens: int, stride: int
) -> float:
    import math

    import torch

    encodings = tokenizer(
        "\n\n".join(texts), return_tensors="pt", truncation=True, max_length=max_tokens
    )
    input_ids = encodings.input_ids.to(model.device)
    tokens = input_ids.size(1)
    if tokens < 2:
        raise ValueError("Perplexity needs at least two tokens")
    losses = []
    for start in range(1, tokens, stride):
        end = min(start + stride, tokens)
        # Causal models shift labels by one. Keep the token before each target window.
        window = input_ids[:, start - 1 : end]
        with torch.no_grad():
            loss = model(window, labels=window).loss
        losses.append(loss * (end - start))
    return math.exp(torch.stack(losses).sum() / (tokens - 1))


def build_long_context_prompt(target_tokens: int, tokenizer) -> str:
    """Put one sentence at the start of a long text and ask for it at the end."""
    filler = "The deployment report discusses memory, quantization, latency, and validation. "
    prompt = f"ANCHOR_FACT: {HIDDEN_SENTENCE}.\n\n"
    while len(tokenizer(prompt + filler, add_special_tokens=False)["input_ids"]) < target_tokens:
        prompt += filler
    return prompt + "\n\nQuestion: Repeat the exact ANCHOR_FACT from the beginning."


def _load_texts(plan: QualityEvalPlan) -> list[str]:
    from datasets import load_dataset

    rows = load_dataset(
        plan.dataset,
        plan.dataset_config_name,
        split=plan.dataset_split,
        revision=revision_for(plan.dataset),
    )
    return list(rows["text"])


def _measure(path: str, plan: QualityEvalPlan, texts: list[str], long_prompt: str) -> dict:
    """Load one model, run the checks that need it here, and free the memory again."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = revision_for(path)
    tokenizer = AutoTokenizer.from_pretrained(path, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        path, revision=revision, device_map="auto", dtype=torch.bfloat16
    )
    model.eval()
    measured: dict[str, Any] = {}
    if GENERATION in plan.checks:
        measured["responses"] = [
            _generate(model, tokenizer, prompt, plan.max_new_tokens) for prompt in plan.prompts
        ]
    if PERPLEXITY in plan.checks:
        measured["perplexity"] = calculate_perplexity(
            model, tokenizer, texts, max_tokens=plan.max_tokens, stride=plan.stride
        )
    if LONG_CONTEXT in plan.checks:
        measured["long_response"] = _generate(model, tokenizer, long_prompt, plan.max_new_tokens)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return measured


def _compare(plan: QualityEvalPlan, base: dict, compressed: dict) -> dict[str, Any]:
    """Put the measurements of both models next to each other."""
    results: dict[str, Any] = {}
    if GENERATION in plan.checks:
        results["generation"] = [
            {"prompt": prompt, "base_response": before, "compressed_response": after}
            for prompt, before, after in zip(
                plan.prompts, base["responses"], compressed["responses"], strict=True
            )
        ]
    if PERPLEXITY in plan.checks:
        before, after = base["perplexity"], compressed["perplexity"]
        results["perplexity"] = {
            "base_perplexity": before,
            "compressed_perplexity": after,
            "delta": after - before,
            "relative_delta_pct": (after / before - 1) * 100,
        }
    if LONG_CONTEXT in plan.checks:
        results["long_context"] = {
            "target_tokens": plan.long_context_tokens,
            "base_contains_anchor": HIDDEN_SENTENCE in base["long_response"],
            "compressed_contains_anchor": HIDDEN_SENTENCE in compressed["long_response"],
            "base_response": base["long_response"],
            "compressed_response": compressed["long_response"],
        }
    return results


def build_lm_eval_command(
    *, model: str, task: str, output_path: str, limit: int | None = None
) -> list[str]:
    revision = revision_for(model)
    model_args = f"pretrained={model}" + (f",revision={revision}" if revision else "")
    command = [sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", model_args]
    command += ["--tasks", task, "--batch_size", "auto", "--output_path", output_path]
    if limit is not None:
        command += ["--limit", str(limit)]
    return command


def read_lm_eval_scores(folder: Path, task: str) -> dict[str, float]:
    """Return the score of each task from the results file that lm_eval wrote."""
    files = sorted(folder.rglob("results_*.json"))
    if not files:
        return {}
    results = json.loads(files[-1].read_text(encoding="utf-8")).get("results", {})
    scores = {}
    for name in task.split(","):
        metrics = results.get(name, {})
        for key in SCORE_NAMES:
            if isinstance(metrics.get(key), int | float):
                scores[name] = float(metrics[key])
                break
    return scores


def _run_lm_eval(model: str, plan: QualityEvalPlan) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="lm-eval-") as folder:
        command = build_lm_eval_command(
            model=model, task=plan.lm_eval_task, output_path=folder, limit=plan.lm_eval_limit
        )
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        return {
            "command": command,
            "returncode": completed.returncode,
            "scores": read_lm_eval_scores(Path(folder), plan.lm_eval_task),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }


def _judge_lm_eval(
    base: dict[str, Any], compressed: dict[str, Any], max_drop: float | None
) -> tuple[list[str], list[str]]:
    """Return the failures and the warnings of the task scores."""
    failures = [
        f"lm_eval stopped with exit code {run['returncode']} for the {label} model"
        for label, run in (("base", base), ("compressed", compressed))
        if run["returncode"] != 0
    ]
    if failures or max_drop is None:
        return failures, []
    tasks = sorted(base["scores"].keys() & compressed["scores"].keys())
    if not tasks:
        return [], ["lm_eval wrote no score that this tool knows; read its output"]
    for task in tasks:
        drop = base["scores"][task] - compressed["scores"][task]
        if drop > max_drop + 1e-9:  # in binary, 0.52 - 0.50 is a little more than 0.02
            failures.append(f"{task} score fell by {drop:.4f}, the limit is {max_drop:.4f}")
    return failures, []


def summarize_quality_results(
    results: dict[str, Any],
    *,
    max_perplexity_delta_pct: float | None,
    max_task_regression: float | None,
    require_long_context_anchor: bool,
) -> dict[str, Any]:
    """Return `fail`, `needs_review` or `pass`, with the reasons."""
    failures: list[str] = []
    warnings: list[str] = []

    if (perplexity := results.get("perplexity")) and max_perplexity_delta_pct is not None:
        delta = perplexity["relative_delta_pct"]
        if delta > max_perplexity_delta_pct:
            failures.append(
                f"perplexity rose by {delta:.2f}%, the limit is {max_perplexity_delta_pct:.2f}%"
            )

    if long_context := results.get("long_context"):
        if not long_context["base_contains_anchor"]:
            warnings.append(
                "the original did not find the hidden sentence, "
                "so this check cannot judge the compressed model"
            )
        elif require_long_context_anchor and not long_context["compressed_contains_anchor"]:
            failures.append("the compressed model did not find the hidden sentence")

    if lm_eval := results.get("lm_eval"):
        task_failures, task_warnings = _judge_lm_eval(
            lm_eval["base"], lm_eval["compressed"], max_task_regression
        )
        failures += task_failures
        warnings += task_warnings

    verdict = "fail" if failures else "needs_review" if warnings else "pass"
    return {"verdict": verdict, "failures": failures, "warnings": warnings}


def run_quality_eval(plan: QualityEvalPlan) -> dict[str, Any]:
    """Run the checks of the plan and judge the result. Each step is written to the JSON file."""
    require(*plan.required_modules, install=INSTALL)
    results: dict[str, Any] = {"plan": asdict(plan)}

    def save(part: dict[str, Any]) -> None:
        results.update(part)
        if plan.output_json:
            path = Path(plan.output_json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")

    if set(plan.checks) - {TASK_METRICS}:
        from transformers import AutoTokenizer

        texts = _load_texts(plan) if PERPLEXITY in plan.checks else []
        long_prompt = ""
        if LONG_CONTEXT in plan.checks:
            tokenizer = AutoTokenizer.from_pretrained(
                plan.base_model, revision=revision_for(plan.base_model)
            )
            long_prompt = build_long_context_prompt(plan.long_context_tokens, tokenizer)
        base = _measure(plan.base_model, plan, texts, long_prompt)
        compressed = _measure(plan.compressed_model, plan, texts, long_prompt)
        save(_compare(plan, base, compressed))
    if TASK_METRICS in plan.checks:
        base = _run_lm_eval(plan.base_model, plan)
        save({"lm_eval": {"base": base, "compressed": _run_lm_eval(plan.compressed_model, plan)}})

    summary = summarize_quality_results(
        results,
        max_perplexity_delta_pct=plan.max_perplexity_delta_pct,
        max_task_regression=plan.max_task_regression,
        require_long_context_anchor=plan.require_long_context_anchor,
    )
    save({"summary": summary})
    if summary["verdict"] == "fail":
        raise QualityGateError("the compressed model failed a check", results)
    return results
