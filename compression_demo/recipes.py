"""The LLM Compressor recipes: as text to copy, as a dry run, and as a job."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from .catalog import ALGORITHMS
from .packages import require
from .revisions import REVISIONS, WIKITEXT, revision_for

INSTALL = "make install-compression"
VLLM = ".venv-vllm/bin/vllm"  # `make install-serving` puts it there

OUTPUT_SUFFIXES = {
    "gptq-w4a16": "W4A16",
    "rtn-w8a16": "W8A16",
    "fp8-dynamic": "FP8-Dynamic",
}

# The class of LLM Compressor and the name of its number format. All three recipes compress the
# Linear layers and leave lm_head in 16 bits.
MODIFIERS = {
    "gptq-w4a16": ("GPTQModifier", "W4A16"),
    "rtn-w8a16": ("QuantizationModifier", "W8A16"),
    "fp8-dynamic": ("QuantizationModifier", "FP8_DYNAMIC"),
}


def default_output_dir(*, model: str, algorithm_key: str) -> str:
    """Return the folder where `quantize` writes this model."""
    name = model.rstrip("/").split("/")[-1].replace(" ", "-")
    return f"outputs/{name}-{OUTPUT_SUFFIXES[algorithm_key]}"


def load_calibration_records(
    calibration_file: str, *, text_column: str = "text"
) -> list[dict[str, str]]:
    """Read calibration texts from a JSONL file, or one text per line from any other file."""
    path = Path(calibration_file)
    texts = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if path.suffix.lower() == ".jsonl" and line.strip():
            row = json.loads(line)
            if text_column not in row:
                raise ValueError(f"{path}:{number} has no text column {text_column!r}")
            line = str(row[text_column])
        if line.strip():
            texts.append({text_column: line.strip()})
    if not texts:
        raise ValueError(f"{path} contains no calibration text")
    return texts


def recipe_snippet(algorithm_key: str) -> str:
    """Return the code that `quantize` runs, for copying into a script."""
    modifier, scheme = MODIFIERS[algorithm_key]
    reads_text = algorithm_key == "gptq-w4a16"
    model = "Qwen/Qwen3-8B"
    lines = [
        "from datasets import load_dataset" if reads_text else "",
        "from llmcompressor import oneshot",
        f"from llmcompressor.modifiers.quantization import {modifier}",
        "",
        "oneshot(",
        f'    model="{model}",',
        f'    model_revision="{REVISIONS[model]}",',
        f'    recipe={modifier}(scheme="{scheme}", targets="Linear", ignore=["lm_head"]),',
        f'    output_dir="{default_output_dir(model=model, algorithm_key=algorithm_key)}",',
    ]
    if reads_text:
        lines += [
            "    dataset=load_dataset(",
            f'        "{WIKITEXT}",',
            '        "wikitext-2-raw-v1",',
            '        split="train",',
            f'        revision="{REVISIONS[WIKITEXT]}",',
            '    ).filter(lambda row: bool(row["text"].strip())),',
            "    max_seq_length=4096,",
            "    num_calibration_samples=256,",
        ]
    return "\n".join(lines).lstrip() + "\n)\n"


def build_vllm_serve_command(
    *,
    model_path: str,
    max_model_len: int = 4096,
    tensor_parallel_size: int = 1,
    port: int = 8000,
    enable_prefix_caching: bool = False,
    fp8_kv_cache: bool = False,
) -> str:
    """Return the vLLM command for a checkpoint that `quantize` wrote.

    vLLM reads the number format from the checkpoint and refuses a `--quantization`
    value that does not match it, so the command has no such option. The server has no
    login, so it only listens on this computer.
    """
    command = [VLLM, "serve", model_path, "--host", "127.0.0.1"]
    command += ["--max-model-len", str(max_model_len)]
    if fp8_kv_cache:
        command += ["--kv-cache-dtype", "fp8"]
    if enable_prefix_caching:
        command.append("--enable-prefix-caching")
    if tensor_parallel_size > 1:
        command += ["--tensor-parallel-size", str(tensor_parallel_size)]
    if port != 8000:
        command += ["--port", str(port)]
    return shlex.join(command)


def describe_quantization(
    *,
    algorithm_key: str,
    model: str,
    output_dir: str,
    dataset: str,
    dataset_config_name: str,
    calibration_file: str | None,
    text_column: str,
    num_calibration_samples: int,
    max_seq_length: int,
) -> str:
    """Say what `quantize` would do, without a GPU."""
    algorithm = ALGORITHMS[algorithm_key]
    lines = [
        "Quantization dry run",
        "--------------------",
        f"Algorithm:   {algorithm.name}",
        f"Package:     {algorithm.package}",
        f"Model:       {model}",
        f"Output:      {output_dir}",
    ]
    if algorithm_key == "gptq-w4a16":
        source = (
            f"{calibration_file} (column {text_column})"
            if calibration_file
            else f"{dataset} / {dataset_config_name}, for a first try only"
        )
        lines += [
            f"Calibration: {source}",
            f"Samples:     {num_calibration_samples}, at most {max_seq_length} tokens each",
        ]
    else:
        lines.append("Calibration: none, this recipe reads no text")
    lines += ["", f"Run it without --dry-run on a GPU, after `{INSTALL}`."]
    return "\n".join(lines)


def _calibration_records(
    *,
    dataset: str,
    dataset_config_name: str,
    calibration_file: str | None,
    text_column: str,
    num_calibration_samples: int,
) -> list[dict[str, str]]:
    if calibration_file:
        return load_calibration_records(calibration_file, text_column=text_column)

    from datasets import load_dataset

    rows = load_dataset(
        dataset,
        dataset_config_name,
        split=f"train[:{num_calibration_samples}]",
        revision=revision_for(dataset),
    )
    texts = [str(row.get(text_column) or "").strip() for row in rows]
    records = [{text_column: text} for text in texts if text]
    if not records:
        raise ValueError(f"{dataset}/{dataset_config_name} has no text column {text_column!r}")
    return records


def run_llmcompressor_quantization(
    *,
    algorithm_key: str,
    model: str,
    output_dir: str,
    dataset: str,
    dataset_config_name: str,
    calibration_file: str | None = None,
    text_column: str = "text",
    num_calibration_samples: int,
    max_seq_length: int,
) -> None:
    """Compress a model with LLM Compressor and save it to `output_dir`."""
    require("datasets", "llmcompressor", "torch", "transformers", install=INSTALL)
    from llmcompressor import oneshot
    from llmcompressor.modifiers import quantization

    modifier, scheme = MODIFIERS[algorithm_key]
    options: dict[str, Any] = {
        "model": model,
        "recipe": getattr(quantization, modifier)(
            scheme=scheme, targets="Linear", ignore=["lm_head"]
        ),
        # With an output folder, oneshot also copies the original tokenizer files. A tokenizer
        # saved by Transformers 5 cannot be read by the Transformers 4 that vLLM 0.23 installs.
        "output_dir": output_dir,
    }
    if revision := revision_for(model):
        options["model_revision"] = revision
    if algorithm_key == "gptq-w4a16":
        from datasets import Dataset

        records = _calibration_records(
            dataset=dataset,
            dataset_config_name=dataset_config_name,
            calibration_file=calibration_file,
            text_column=text_column,
            num_calibration_samples=num_calibration_samples,
        )
        options |= {
            "dataset": Dataset.from_list(records),
            "text_column": text_column,
            "max_seq_length": max_seq_length,
            "num_calibration_samples": num_calibration_samples,
        }
    oneshot(**options)
