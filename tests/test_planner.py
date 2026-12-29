from __future__ import annotations

import pytest

from compression_demo.model_specs import MODEL_PRESETS, generic_architecture
from compression_demo.planner import (
    build_plan,
    estimate_serving_memory,
    recommend_instances,
    requests_that_fit,
    select_algorithm,
)

QWEN3_8B = MODEL_PRESETS["qwen3-8b"]
QWEN3_06B = MODEL_PRESETS["qwen3-0.6b"]


def test_weights_of_qwen3_8b_match_the_measured_size() -> None:
    def weights(scheme: str) -> float:
        estimate = estimate_serving_memory(QWEN3_8B, scheme, context_tokens=1, concurrency=1)
        return round(estimate.weight_gib, 2)

    assert weights("bf16") == 15.26  # vLLM reported 15.27 GiB on an RTX 4090
    assert weights("fp8-dynamic") == 8.79  # vLLM reported 8.80 GiB
    assert weights("w8a16") == 8.79
    assert weights("w4a16") == 5.55


def test_estimate_adds_cache_allowance_and_buffer() -> None:
    estimate = estimate_serving_memory(QWEN3_8B, "w4a16", context_tokens=4096, concurrency=4)

    assert estimate.kv_cache_gib == 2.25
    assert estimate.runtime_overhead_gib == 2.0
    assert estimate.safety_buffer_gib == 1.0
    assert round(estimate.total_gib, 2) == 10.80


def test_kv_cache_uses_the_head_size_of_the_config() -> None:
    # 28 layers x 2 x 8 heads x 128 x 2 bytes for each token
    estimate = estimate_serving_memory(QWEN3_06B, "bf16", context_tokens=4096, concurrency=4)
    assert estimate.kv_cache_gib == 1.75


@pytest.mark.parametrize(
    ("scheme", "kv_cache_bits", "expected"),
    [("bf16", 16, 7), ("fp8-dynamic", 16, 19), ("fp8-dynamic", 8, 39), ("w4a16", 16, 25)],
)
def test_requests_that_fit_on_24_gib(scheme: str, kv_cache_bits: int, expected: int) -> None:
    count = requests_that_fit(
        QWEN3_8B, scheme, gpu_gib=24, context_tokens=4096, kv_cache_bits=kv_cache_bits
    )
    assert count == expected
    totals = [
        estimate_serving_memory(
            QWEN3_8B, scheme, context_tokens=4096, concurrency=n, kv_cache_bits=kv_cache_bits
        ).total_gib
        for n in (count, count + 1)
    ]
    assert totals[0] <= 24 < totals[1]


def test_no_request_fits_when_the_weights_are_too_large() -> None:
    assert requests_that_fit(QWEN3_8B, "bf16", gpu_gib=16, context_tokens=4096) == 0


@pytest.mark.parametrize(
    ("goal", "hardware", "expected"),
    [
        ("fit-memory", "hopper", "gptq-w4a16"),
        ("throughput", "hopper", "fp8-dynamic"),
        ("quality", "ada", "fp8-dynamic"),
        # Ampere has no FP8 kernels.
        ("quality", "ampere", "rtn-w8a16"),
        ("throughput", "ampere", "gptq-w4a16"),
    ],
)
def test_select_algorithm(goal: str, hardware: str, expected: str) -> None:
    assert select_algorithm(goal=goal, hardware=hardware) == expected


def test_recommendations_are_the_smallest_gpus_that_support_the_format() -> None:
    choices = recommend_instances(required_gib=20, min_compute_capability=8.9)

    assert [choice.instance.memory_gib for choice in choices] == [24, 24, 48, 80]
    assert all(choice.instance.compute_capability >= 8.9 for choice in choices)


def test_a_model_that_is_too_large_is_split() -> None:
    (choice,) = recommend_instances(required_gib=400, min_compute_capability=8.0)

    assert not choice.fits
    assert "3 cards" in choice.reason


def test_plan_names_the_memory_of_the_compression_job() -> None:
    plan = build_plan(QWEN3_8B, "gptq-w4a16", context_tokens=4096, concurrency=4)

    assert plan.scheme_key == "w4a16"
    assert round(plan.compression_memory.gpu_gib, 2) == 2.35
    assert round(plan.compression_memory.cpu_gib, 1) == 18.3


def test_wrong_numbers_are_refused() -> None:
    with pytest.raises(ValueError, match="context_tokens must be positive"):
        estimate_serving_memory(QWEN3_8B, "w4a16", context_tokens=0, concurrency=1)
    unknown = generic_architecture(layers=32, hidden_size=4096, kv_head_ratio=1.0)
    with pytest.raises(ValueError, match="no parameter count"):
        estimate_serving_memory(unknown, "w4a16", context_tokens=1, concurrency=1)
