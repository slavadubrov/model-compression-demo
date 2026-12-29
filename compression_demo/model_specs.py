"""The numbers of a model that the memory estimate needs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The recipes compress the Linear layers inside the decoder. The embedding, lm_head and the
# norms stay in 16 bits. This is the share in Qwen3-8B, used when a model does not say more.
ASSUMED_QUANTIZED_SHARE = 0.848

# These models have separate q, k, v and o projections and an MLP with a gate, so their
# parameters can be counted from the config.
COUNTABLE_MODEL_TYPES = {"llama", "mistral", "qwen2", "qwen3"}


@dataclass(frozen=True)
class ModelArchitecture:
    name: str
    params_b: float | None
    layers: int
    hidden_size: int
    kv_head_ratio: float  # size of the keys of one token, as a share of hidden_size
    source: str
    quantized_share: float = ASSUMED_QUANTIZED_SHARE
    notes: tuple[str, ...] = ()


def _first_number(config: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int | float) and value > 0:
            return int(value)
    return None


def _count_parameters(
    config: dict[str, Any], *, layers: int, hidden: int, heads: int, kv_heads: int, head_dim: int
) -> tuple[int, int] | None:
    """Return the parameters in the compressed layers and in the whole model."""
    intermediate = _first_number(config, "intermediate_size")
    vocab = _first_number(config, "vocab_size")
    if config.get("model_type") not in COUNTABLE_MODEL_TYPES or not intermediate or not vocab:
        return None
    attention = 2 * hidden * head_dim * (heads + kv_heads)
    mlp = 3 * hidden * intermediate
    compressed = layers * (attention + mlp)
    embeddings = vocab * hidden * (1 if config.get("tie_word_embeddings") else 2)
    norms = hidden * (2 * layers + 1)
    return compressed, compressed + embeddings + norms


def architecture_from_config(
    config: dict[str, Any], *, name: str, source: str
) -> ModelArchitecture:
    """Read a config in the format of Hugging Face's config.json."""
    notes: list[str] = []
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        config = text_config
        notes.append("Read the language model from the nested text_config.")

    layers = _first_number(config, "num_hidden_layers", "n_layer", "num_layers")
    hidden = _first_number(config, "hidden_size", "n_embd", "d_model")
    heads = _first_number(config, "num_attention_heads", "n_head", "num_heads")
    if layers is None or hidden is None or heads is None:
        raise ValueError(f"{source} needs num_hidden_layers, hidden_size and num_attention_heads")
    kv_heads = _first_number(config, "num_key_value_heads", "n_kv_heads", "num_kv_heads")
    if kv_heads is None:
        kv_heads = heads
        notes.append("No num_key_value_heads: assuming one key and value head per attention head.")
    head_dim = _first_number(config, "head_dim") or hidden // heads

    counts = _count_parameters(
        config, layers=layers, hidden=hidden, heads=heads, kv_heads=kv_heads, head_dim=head_dim
    )
    if counts is None:
        params_b, share = None, ASSUMED_QUANTIZED_SHARE
        notes.append(f"Assuming that {share:.1%} of the weights are compressed, as in Qwen3-8B.")
    else:
        compressed, total = counts
        params_b, share = total / 1e9, compressed / total
    return ModelArchitecture(
        name=name,
        params_b=params_b,
        layers=layers,
        hidden_size=hidden,
        kv_head_ratio=kv_heads * head_dim / hidden,
        source=source,
        quantized_share=share,
        notes=tuple(notes),
    )


def architecture_from_hf_config(path: str) -> ModelArchitecture:
    """Read a local config.json."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    name = config.get("_name_or_path") or config.get("model_type") or Path(path).stem
    return architecture_from_config(config, name=str(name), source=path)


def generic_architecture(
    *, layers: int, hidden_size: int, kv_head_ratio: float
) -> ModelArchitecture:
    return ModelArchitecture(
        name="Generic architecture",
        params_b=None,
        layers=layers,
        hidden_size=hidden_size,
        kv_head_ratio=kv_head_ratio,
        source="command line options",
        notes=(
            "Pass --model-preset or --hf-config for the real numbers of a model.",
            f"Assuming that {ASSUMED_QUANTIZED_SHARE:.1%} of the weights are compressed, "
            "as in Qwen3-8B.",
        ),
    )


MODEL_PRESETS: dict[str, ModelArchitecture] = {
    "qwen3-0.6b": architecture_from_config(
        {
            "model_type": "qwen3",
            "num_hidden_layers": 28,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 3072,
            "vocab_size": 151936,
            "tie_word_embeddings": True,
        },
        name="Qwen3 0.6B",
        source="config.json of Qwen/Qwen3-0.6B",
    ),
    "qwen3-8b": architecture_from_config(
        {
            "model_type": "qwen3",
            "num_hidden_layers": 36,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "vocab_size": 151936,
            "tie_word_embeddings": False,
        },
        name="Qwen3 8B",
        source="config.json of Qwen/Qwen3-8B",
    ),
}
