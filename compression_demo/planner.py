"""Estimate the memory of a model on a GPU and choose a recipe."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .catalog import ALGORITHMS, ARCH_TO_COMPUTE_CAPABILITY, GPU_INSTANCES, SCHEMES, GPUInstance
from .model_specs import ASSUMED_QUANTIZED_SHARE, ModelArchitecture

BYTES_PER_GIB = 1024**3
GOALS = ("fit-memory", "throughput", "latency", "quality")

# Allowances for what cannot be calculated from the config.
ENGINE_SHARE, ENGINE_MIN_GIB = 0.15, 2.0  # of the weights: activations and the engine itself
BUFFER_SHARE, BUFFER_MIN_GIB = 0.10, 1.0  # of everything: room for peaks


@dataclass(frozen=True)
class MemoryEstimate:
    params_b: float
    scheme_key: str
    weight_gib: float
    kv_cache_gib: float
    runtime_overhead_gib: float
    safety_buffer_gib: float
    total_gib: float


@dataclass(frozen=True)
class CompressionMemoryEstimate:
    cpu_gib: float
    gpu_gib: float


@dataclass(frozen=True)
class InstanceRecommendation:
    instance: GPUInstance
    fits: bool
    headroom_gib: float
    reason: str


@dataclass(frozen=True)
class CompressionPlan:
    algorithm_key: str
    scheme_key: str
    serving_memory: MemoryEstimate
    compression_memory: CompressionMemoryEstimate
    recommendations: tuple[InstanceRecommendation, ...]


def _require_positive(**values: float) -> None:
    for name, value in values.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")


def average_weight_bits(scheme_key: str, quantized_share: float = ASSUMED_QUANTIZED_SHARE) -> float:
    """Bits per parameter of the whole model. The layers that are not compressed keep 16 bits."""
    return SCHEMES[scheme_key].weight_bits * quantized_share + 16 * (1 - quantized_share)


def estimate_weight_gib(
    params_b: float, scheme_key: str, quantized_share: float = ASSUMED_QUANTIZED_SHARE
) -> float:
    """Size of the weights. The scale factors of the compressed layers are not counted."""
    _require_positive(params_b=params_b)
    bits = average_weight_bits(scheme_key, quantized_share)
    return params_b * 1e9 * bits / 8 / BYTES_PER_GIB


def estimate_kv_cache_gib(
    *,
    layers: int,
    hidden_size: int,
    context_tokens: int,
    concurrency: int,
    kv_cache_bits: float = 16,
    kv_head_ratio: float = 1.0,
) -> float:
    """Size of the KV cache: one key and one value for each token, layer and request."""
    _require_positive(
        layers=layers,
        hidden_size=hidden_size,
        context_tokens=context_tokens,
        concurrency=concurrency,
        kv_cache_bits=kv_cache_bits,
        kv_head_ratio=kv_head_ratio,
    )
    numbers = 2 * layers * hidden_size * kv_head_ratio * context_tokens * concurrency
    return numbers * kv_cache_bits / 8 / BYTES_PER_GIB


def estimate_serving_memory(
    model: ModelArchitecture,
    scheme_key: str,
    *,
    context_tokens: int,
    concurrency: int,
    kv_cache_bits: float = 16,
) -> MemoryEstimate:
    """Weights and KV cache, plus an allowance for the engine and a safety buffer."""
    if model.params_b is None:
        raise ValueError(f"{model.name} has no parameter count")
    weights = estimate_weight_gib(model.params_b, scheme_key, model.quantized_share)
    kv_cache = estimate_kv_cache_gib(
        layers=model.layers,
        hidden_size=model.hidden_size,
        context_tokens=context_tokens,
        concurrency=concurrency,
        kv_cache_bits=kv_cache_bits,
        kv_head_ratio=model.kv_head_ratio,
    )
    overhead = max(ENGINE_MIN_GIB, weights * ENGINE_SHARE)
    subtotal = weights + kv_cache + overhead
    buffer = max(BUFFER_MIN_GIB, subtotal * BUFFER_SHARE)
    return MemoryEstimate(
        params_b=model.params_b,
        scheme_key=scheme_key,
        weight_gib=weights,
        kv_cache_gib=kv_cache,
        runtime_overhead_gib=overhead,
        safety_buffer_gib=buffer,
        total_gib=subtotal + buffer,
    )


def requests_that_fit(
    model: ModelArchitecture,
    scheme_key: str,
    *,
    gpu_gib: float,
    context_tokens: int,
    kv_cache_bits: float = 16,
) -> int:
    """Count the requests that one GPU can hold at the same time."""
    _require_positive(gpu_gib=gpu_gib)
    one = estimate_serving_memory(
        model,
        scheme_key,
        context_tokens=context_tokens,
        concurrency=1,
        kv_cache_bits=kv_cache_bits,
    )
    without_buffer = min(gpu_gib / (1 + BUFFER_SHARE), gpu_gib - BUFFER_MIN_GIB)
    for_cache = without_buffer - one.weight_gib - one.runtime_overhead_gib
    return max(0, int(for_cache / one.kv_cache_gib))


def estimate_compression_memory(
    model: ModelArchitecture, algorithm_key: str
) -> CompressionMemoryEstimate:
    """Memory of the compression job: the GPU holds one layer at a time, the CPU the whole model."""
    if model.params_b is None:
        raise ValueError(f"{model.name} has no parameter count")
    source_gib = estimate_weight_gib(model.params_b, "bf16")
    uses_gptq = ALGORITHMS[algorithm_key].scheme_key == "w4a16"
    # GPTQ also keeps the Hessian of the layer on the GPU.
    layer_gib = source_gib / model.layers * (2.0 if uses_gptq else 1.15)
    gpu_gib = max(2.0, layer_gib + 1.5)
    if uses_gptq:
        matrix_gib = model.hidden_size**2 * 2 / BYTES_PER_GIB
        gpu_gib = max(gpu_gib, matrix_gib * 2 + 1.5)
    return CompressionMemoryEstimate(cpu_gib=source_gib * 1.2, gpu_gib=gpu_gib)


def recommend_instances(
    *, required_gib: float, min_compute_capability: float, max_results: int = 4
) -> tuple[InstanceRecommendation, ...]:
    """Return the smallest GPUs that have enough memory and support the number format."""
    _require_positive(required_gib=required_gib)
    candidates = sorted(
        (gpu for gpu in GPU_INSTANCES if gpu.compute_capability >= min_compute_capability),
        key=lambda gpu: (gpu.memory_gib, gpu.compute_capability, gpu.name),
    )
    if not candidates:
        return ()
    fitting = [gpu for gpu in candidates if gpu.memory_gib >= required_gib][:max_results]
    if fitting:
        return tuple(
            InstanceRecommendation(
                instance=gpu,
                fits=True,
                headroom_gib=gpu.memory_gib - required_gib,
                reason=f"fits, {gpu.memory_gib - required_gib:.1f} GiB free",
            )
            for gpu in fitting
        )
    largest = candidates[-1]
    cards = math.ceil(required_gib / largest.memory_gib)
    return (
        InstanceRecommendation(
            instance=largest,
            fits=False,
            headroom_gib=largest.memory_gib - required_gib,
            reason=f"no single GPU of the list fits, split the model over {cards} cards",
        ),
    )


def select_algorithm(*, goal: str, hardware: str) -> str:
    """Choose the recipe for one of the GOALS and a GPU generation."""
    fp8 = SCHEMES["fp8-dynamic"]
    if goal == "fit-memory":
        return "gptq-w4a16"
    if ARCH_TO_COMPUTE_CAPABILITY[hardware] >= fp8.min_compute_capability:
        return "fp8-dynamic"
    return "rtn-w8a16" if goal == "quality" else "gptq-w4a16"


def build_plan(
    model: ModelArchitecture,
    algorithm_key: str,
    *,
    context_tokens: int,
    concurrency: int,
    kv_cache_bits: float = 16,
) -> CompressionPlan:
    """Estimate the serving and the compression memory, and choose GPUs."""
    scheme = SCHEMES[ALGORITHMS[algorithm_key].scheme_key]
    serving = estimate_serving_memory(
        model,
        scheme.key,
        context_tokens=context_tokens,
        concurrency=concurrency,
        kv_cache_bits=kv_cache_bits,
    )
    return CompressionPlan(
        algorithm_key=algorithm_key,
        scheme_key=scheme.key,
        serving_memory=serving,
        compression_memory=estimate_compression_memory(model, algorithm_key),
        recommendations=recommend_instances(
            required_gib=serving.total_gib,
            min_compute_capability=scheme.min_compute_capability,
        ),
    )
