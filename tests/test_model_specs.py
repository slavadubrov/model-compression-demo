from __future__ import annotations

import json
import pathlib

import pytest

from compression_demo.model_specs import (
    ASSUMED_QUANTIZED_SHARE,
    MODEL_PRESETS,
    architecture_from_hf_config,
)


def write_config(folder: pathlib.Path, config: dict) -> str:
    path = folder / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def test_presets_are_counted_from_the_config() -> None:
    large, small = MODEL_PRESETS["qwen3-8b"], MODEL_PRESETS["qwen3-0.6b"]

    # The Hub reports 8,190,735,360 parameters for Qwen3-8B.
    assert large.params_b == pytest.approx(8.190735360, abs=1e-5)
    assert (large.layers, large.hidden_size, large.kv_head_ratio) == (36, 4096, 0.25)
    assert round(large.quantized_share, 3) == ASSUMED_QUANTIZED_SHARE
    assert small.params_b == pytest.approx(0.596, abs=1e-3)
    assert small.kv_head_ratio == 1.0  # 8 heads x 128 = hidden size 1024
    assert round(small.quantized_share, 3) == 0.739


def test_a_known_model_type_needs_no_parameter_count(tmp_path: pathlib.Path) -> None:
    config = {
        "model_type": "llama",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "tie_word_embeddings": False,
    }
    model = architecture_from_hf_config(write_config(tmp_path, config))

    assert model.params_b == pytest.approx(8.03, abs=0.01)  # Llama 3.1 8B
    assert model.kv_head_ratio == 0.25
    assert model.notes == ()


def test_other_models_say_what_is_assumed(tmp_path: pathlib.Path) -> None:
    config = {
        "_name_or_path": "Qwen/Qwen3.5-9B",
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
        },
    }
    model = architecture_from_hf_config(write_config(tmp_path, config))

    assert (model.name, model.layers, model.kv_head_ratio) == ("Qwen/Qwen3.5-9B", 32, 0.25)
    assert model.params_b is None
    assert model.quantized_share == ASSUMED_QUANTIZED_SHARE
    assert "nested text_config" in model.notes[0]
    assert "Assuming that 84.8%" in model.notes[1]


def test_a_config_without_sizes_is_refused(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="needs num_hidden_layers"):
        architecture_from_hf_config(write_config(tmp_path, {"model_type": "llama"}))
