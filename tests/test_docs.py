"""The commands in the README and in the guide must exist."""

from __future__ import annotations

import html
import json
import re
import shlex
from pathlib import Path

import pytest

from compression_demo.catalog import GPU_INSTANCES, SCHEMES
from compression_demo.cli import build_parser, main
from compression_demo.model_specs import MODEL_PRESETS

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
GUIDE = (ROOT / "index.html").read_text(encoding="utf-8")


def commands() -> list[str]:
    blocks = re.findall(r"^```(?:bash|sh)\n(.*?)^```", README, flags=re.DOTALL | re.MULTILINE)
    blocks += [html.unescape(code) for code in re.findall(r"<pre><code>(.*?)</code>", GUIDE, re.S)]
    lines = "\n".join(blocks).replace("\\\n", " ").splitlines()
    return [" ".join(line.split(" #")[0].split()) for line in lines if "demo.py" in line]


@pytest.mark.parametrize("command", commands())
def test_every_demo_command_is_accepted(command: str) -> None:
    words = shlex.split(command)
    build_parser().parse_args(words[words.index("demo.py") + 1 :])


def test_every_make_target_exists() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-z0-9-]+):", makefile, flags=re.MULTILINE))
    named = set(re.findall(r"\bmake ([a-z][a-z0-9-]+)", README))

    assert "check" in named
    assert named <= targets


def test_calculator_starts_with_qwen3_8b() -> None:
    model = MODEL_PRESETS["qwen3-8b"]
    values = dict(re.findall(r'<input id="(\w+)"[^>]* value="([\d.]+)"', GUIDE))

    assert float(values["params"]) == round(model.params_b or 0, 2)
    assert int(values["layers"]) == model.layers
    assert int(values["hidden"]) == model.hidden_size
    assert float(values["kvratio"]) == model.kv_head_ratio
    assert float(values["share"]) == round(model.quantized_share * 100, 1)


def test_calculator_uses_the_formats_and_gpus_of_the_planner() -> None:
    found = re.search(r'<script type="application/json" id="catalog">(.*?)</script>', GUIDE, re.S)
    assert found
    data = json.loads(found.group(1))

    assert [tuple(scheme.values()) for scheme in data["schemes"]] == [
        (item.key, item.label, item.weight_bits, item.min_compute_capability)
        for item in SCHEMES.values()
    ]
    assert [tuple(gpu.values()) for gpu in data["gpus"]] == [
        (item.name, item.memory_gib, item.compute_capability) for item in GPU_INSTANCES
    ]


def test_saved_numbers_in_the_readme() -> None:
    saved = json.loads((ROOT / "reports/rtx4090-fp8-comparison.json").read_text(encoding="utf-8"))

    for name in ("Qwen3-8B", "Qwen3-0.6B"):
        speeds = [
            f"{run['generated_tokens_per_second']:.1f} tokens/s"
            for run in saved["runs"]
            if run["model"].endswith(name)
        ]
        assert f"| {name} | {' | '.join(speeds)} |" in README


def test_output_in_the_readme_is_the_real_output(capsys: pytest.CaptureFixture[str]) -> None:
    plan = next(command for command in commands() if "demo.py plan --model-preset" in command)
    main(shlex.split(plan)[4:])
    printed = capsys.readouterr().out.splitlines()

    (block,) = re.findall(r"^```text\n(Model:.*?)  - \.\.\.\n```", README, flags=re.S | re.M)
    assert printed[: len(block.splitlines())] == block.splitlines()
