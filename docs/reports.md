# Saved reports

`reports/` holds the results of two runs from 29 June 2026. Both used one computer with an NVIDIA RTX 4090 (24 GB) under WSL2. Nobody has repeated them with the package versions that `uv.lock` names now.

| File | Content |
| --- | --- |
| `rtx4090-fp8-comparison.json` | Speed and memory of two models in vLLM, with 16-bit and 8-bit weights |
| `rtx4090-fp8-comparison.html` | The same data as a page with charts. It needs no other files. |
| `Qwen3-0.6B-W8A16-quality.json` | Qwen3-0.6B with 8-bit weights compared with the original |

## Speed and memory

| Model | Setting | Tokens/s | Weights, GiB | GPU memory in use, GiB |
| --- | --- | ---: | ---: | ---: |
| Qwen3-8B | `bf16` | 84.58 | 15.27 | 22.39 |
| Qwen3-8B | `fp8-dynamic` | 122.24 | 8.80 | 22.97 |
| Qwen3-8B | `fp8-dynamic-kv` | 49.36 | 8.80 | 22.89 |
| Qwen3-0.6B | `bf16` | 297.78 | 1.12 | 23.14 |
| Qwen3-0.6B | `fp8-dynamic` | 348.78 | 0.72 | 22.91 |
| Qwen3-0.6B | `fp8-dynamic-kv` | 210.29 | 0.72 | 22.97 |

- **One measurement for each row.** Both prompts went to the server in one request. They have 23 tokens together, and the model wrote 32 tokens for each. This says nothing about long prompts or many users.
- **vLLM converted the weights itself.** The FP8 rows start the server with the original model and `--quantization=fp8_per_block`. They do not use a model that `quantize` wrote.
- **Weights** is `model_memory_gib` in the file. It comes from vLLM's log line `Model loading took X GiB`.
- **GPU memory in use** is `gpu_memory_delta_gib`: the memory that `nvidia-smi` showed during the run minus the memory before it. vLLM reserves most of the card for the KV cache, so all rows look alike.
- **Versions:** vLLM 0.23.0, PyTorch 2.11.0 with CUDA 13.0, Transformers 5.12.1, Python 3.11.11. vLLM ran with `--max-model-len 2048` and `--gpu-memory-utilization 0.92`.

Measure again on your GPU:

```bash
make install-serving
make gpu-bench-vllm                                                 # 3 measurements, 64 new tokens
make gpu-bench-vllm ARGS="--max-new-tokens 32 --repeat-runs 1"      # the settings of the saved run
```

The new files go to `outputs/gpu-benchmark.json` and `outputs/gpu-benchmark.html`.

## Quality

The [README](../README.md#compare-it-with-the-original) shows the four results of this file.

The file has two verdicts, because the tool of June 2026 could not read the scores that `lm_eval` printed:

- `summary` is the verdict of June: `needs_review` with two warnings.
- `checked_again` holds the two scores from the printed table and the verdict of the present rules: `needs_review` with one warning.

Until December 2026 the name of the file was `Qwen3-0.6B-W4A16-quality.json`. The compressed model has 8-bit weights, so the name was wrong. `plan.output_json` in the file still shows it.

Compare your own models:

```bash
make install-compression
make quantize     MODEL=Qwen/Qwen3-0.6B ALGORITHM=rtn-w8a16
make quality-eval MODEL=Qwen/Qwen3-0.6B ALGORITHM=rtn-w8a16
```

The result goes to `outputs/Qwen3-0.6B-W8A16-quality.json`.
