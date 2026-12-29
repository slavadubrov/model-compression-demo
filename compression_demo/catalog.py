"""The recipes, the number formats and the GPUs that the planner knows."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantizationScheme:
    key: str
    label: str
    weight_bits: float
    min_compute_capability: float  # NVIDIA's number for the GPU generation


@dataclass(frozen=True)
class CompressionAlgorithm:
    key: str
    name: str
    package: str
    scheme_key: str
    calibration: str
    best_for: str


@dataclass(frozen=True)
class GPUInstance:
    name: str
    memory_gib: float
    compute_capability: float
    cloud_examples: str


SCHEMES: dict[str, QuantizationScheme] = {
    scheme.key: scheme
    for scheme in (
        QuantizationScheme("bf16", "16-bit weights, not compressed", 16, 7.0),
        QuantizationScheme("w8a16", "W8A16 weight-only", 8, 8.0),
        QuantizationScheme("w4a16", "W4A16 weight-only", 4, 8.0),
        QuantizationScheme("fp8-dynamic", "W8A8 FP8 dynamic", 8, 8.9),
    )
}


ALGORITHMS: dict[str, CompressionAlgorithm] = {
    algorithm.key: algorithm
    for algorithm in (
        CompressionAlgorithm(
            key="rtn-w8a16",
            name="Round-to-nearest W8A16",
            package="llm-compressor QuantizationModifier",
            scheme_key="w8a16",
            calibration="none",
            best_for="a quick first try, and GPUs older than Ada",
        ),
        CompressionAlgorithm(
            key="gptq-w4a16",
            name="GPTQ W4A16",
            package="llm-compressor GPTQModifier",
            scheme_key="w4a16",
            calibration="text like your real prompts",
            best_for="a model that does not fit on the GPU",
        ),
        CompressionAlgorithm(
            key="fp8-dynamic",
            name="Dynamic FP8 W8A8",
            package="llm-compressor QuantizationModifier",
            scheme_key="fp8-dynamic",
            calibration="none",
            best_for="more tokens per second on Ada, Hopper or newer",
        ),
    )
}


GPU_INSTANCES: tuple[GPUInstance, ...] = (
    GPUInstance("NVIDIA T4 16GB", 16, 7.5, "AWS g4dn, GCP T4"),
    GPUInstance("NVIDIA L4 24GB", 24, 8.9, "AWS g6, GCP G2"),
    GPUInstance("NVIDIA A10G 24GB", 24, 8.6, "AWS g5"),
    GPUInstance("RTX 4090 24GB", 24, 8.9, "local workstation"),
    GPUInstance("NVIDIA A100 40GB", 40, 8.0, "AWS p4d, Azure ND A100"),
    GPUInstance("NVIDIA L40S 48GB", 48, 8.9, "AWS g6e"),
    GPUInstance("NVIDIA A100 80GB", 80, 8.0, "AWS p4de, Azure NDm A100"),
    GPUInstance("NVIDIA H100 80GB", 80, 9.0, "AWS p5, GCP A3, Azure ND H100"),
    GPUInstance("NVIDIA H200 141GB", 141, 9.0, "AWS p5e"),
    GPUInstance("NVIDIA B200 180GB", 180, 10.0, "AWS p6"),
)


# The names that `plan --hardware` accepts. The recipes write checkpoints for vLLM on NVIDIA GPUs.
ARCH_TO_COMPUTE_CAPABILITY = {
    "pascal": 6.0,
    "volta": 7.0,
    "turing": 7.5,
    "ampere": 8.0,
    "ada": 8.9,
    "hopper": 9.0,
    "blackwell": 10.0,
}
