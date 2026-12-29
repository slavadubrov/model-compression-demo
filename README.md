# Model compression demo

A command-line tool for people who run an open LLM on their own GPU. It answers three questions:

1. **Does the model fit?** Estimate the memory with 16, 8 or 4 bits for each weight. No GPU needed.
2. **How do I compress it?** Make a smaller model with [LLM Compressor](https://github.com/vllm-project/llm-compressor) and serve it with [vLLM](https://github.com/vllm-project/vllm).
3. **Is it still good enough?** Compare it with the original and get `pass`, `fail` or `needs_review`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/one-card-four-settings.dark.svg">
  <img alt="Qwen3-8B on a 24 GB card with four settings. An 8-bit cache doubles the room for requests from 19 to 39, but it was the slowest setting with 49.4 tokens per second." src="docs/diagrams/one-card-four-settings.svg" width="840">
</picture>

Smaller weights leave more memory for the KV cache. The cache stores what the model has already computed for each running request, so a server with more cache can answer more people at the same time.

The tool belongs to the article [Model Quantization Guide: Foundations to Production Serving](https://slavadubrov.com/blog/2026/07/05/model-quantization-in-2026-from-foundations-to-production-serving/). The article uses commit `62da453` and shows an older estimate: 10.44 GiB for the first example below, now 10.80 GiB.

## Start without a GPU

You need [uv](https://docs.astral.sh/uv/) and Make. This does not install PyTorch.

```bash
git clone https://github.com/slavadubrov/model-compression-demo.git
cd model-compression-demo
make setup
uv run python demo.py plan \
  --model-preset qwen3-8b --goal fit-memory --hardware ampere --context 4096 --concurrency 4
```

```text
Model:            Qwen3 8B (config.json of Qwen/Qwen3-8B)
Parameters:       8.19 billion, 84.8% in the layers that are compressed
Layers:           36, hidden size 4096, KV ratio 0.250
Recipe:           gptq-w4a16, GPTQ W4A16
To compress it:   2.35 GiB on the GPU, 18.31 GiB of CPU memory
To serve it:      10.80 GiB on the GPU
Smallest GPUs with this memory:
  - NVIDIA A10G 24GB (AWS g5): fits, 13.2 GiB free
  - ...
```

`estimate` shows the parts of this number. With `--gpu-gib` it counts the requests that fit on your card:

```bash
uv run python demo.py estimate \
  --model-preset qwen3-8b --scheme w4a16 --context 4096 --concurrency 4 --gpu-gib 24
```

You can also open `index.html` in a browser. It is a calculator with the same formula.

## Compress a model

This needs an NVIDIA GPU. The result goes to `outputs/Qwen3-8B-W4A16`.

```bash
make install-compression
uv run python demo.py quantize \
  --algorithm gptq-w4a16 --model Qwen/Qwen3-8B --calibration-file my-prompts.jsonl
```

| Recipe | Weights | Use it when | Needs text |
| --- | --- | --- | --- |
| `gptq-w4a16` | 4 bits | the model does not fit on the GPU | yes |
| `fp8-dynamic` | 8 bits | you want more tokens per second and have an Ada, Hopper or newer GPU | no |
| `rtn-w8a16` | 8 bits | you want a quick first try, or your GPU is older | no |

GPTQ reads text to decide how to round the weights. Give it prompts like your real ones, in the form of [this example](examples/representative_calibration.jsonl). Without `--calibration-file` it uses WikiText, which is good enough for a first try only.

Add `--dry-run` to see the settings without running anything. `demo.py recipe` prints the same step as a short Python script.

## Serve it

vLLM needs other package versions than LLM Compressor, so it gets its own environment.

```bash
make install-serving
uv run python demo.py serve-command --algorithm gptq-w4a16
```

This prints the command that starts the server:

```text
.venv-vllm/bin/vllm serve outputs/Qwen3-8B-W4A16 --host 127.0.0.1 --max-model-len 4096
```

## Compare it with the original

```bash
uv run python demo.py quality-eval \
  --base-model Qwen/Qwen3-8B --compressed-model outputs/Qwen3-8B-W4A16 \
  --output-json outputs/quality.json
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/needs-review.dark.svg">
  <img alt="Four checks of Qwen3-0.6B with 8-bit weights. It stays within every limit. The original did not find the hidden sentence, so the verdict is needs_review." src="docs/diagrams/needs-review.svg" width="840">
</picture>

| Check | `fail` when | Change it with |
| --- | --- | --- |
| Same answers to your prompts | never, you read them | `--prompt` |
| Perplexity on WikiText | it rises by more than 5% | `--max-perplexity-delta-pct` |
| A sentence hidden in a long text | only the original finds it | `--long-context-tokens` |
| A task from [lm_eval](https://github.com/EleutherAI/lm-evaluation-harness) | the score falls by more than 0.02 | `--lm-eval-task`, `--max-task-regression` |

`needs_review` means that a check could not decide. The exit code is 2 for `fail` and 0 for the other two, so a script can stop there. The default of 50 questions is small: in the figure the random error is larger than the limit. Use a higher `--lm-eval-limit` for a real decision.

## Measured on an RTX 4090

One measurement with two short prompts, 29 June 2026, vLLM 0.23.0:

| Model | 16-bit weights | 8-bit weights (FP8) | 8-bit weights and 8-bit cache |
| --- | ---: | ---: | ---: |
| Qwen3-8B | 84.6 tokens/s | 122.2 tokens/s | 49.4 tokens/s |
| Qwen3-0.6B | 297.8 tokens/s | 348.8 tokens/s | 210.3 tokens/s |

vLLM converted the weights itself while it loaded the original model, so this does not measure the output of `quantize`. Nobody has repeated the runs with the present package versions. `make gpu-bench-vllm` measures on your GPU. [Saved reports](docs/reports.md) has the memory values and all settings.

## Other models

Download the `config.json` of the model and pass it. For Llama, Mistral, Qwen2 and Qwen3 the tool counts the parameters itself; for other models add `--params-b`.

```bash
uv run python demo.py plan --hf-config ./config.json --params-b 13 --hardware hopper
```

`quantize` and `quality-eval` use a fixed commit for the two Qwen3 models and WikiText ([revisions.py](compression_demo/revisions.py)). For any other name they take the newest version and say so.

## How the estimate is made

| Part | Formula | First example |
| --- | --- | ---: |
| Weights | parameters × average bits / 8 | 5.55 GiB |
| KV cache | 2 × layers × hidden size × KV ratio × tokens × requests × 2 bytes | 2.25 GiB |
| Engine | 15% of the weights, at least 2 GiB | 2.00 GiB |
| Safety buffer | 10% of the sum, at least 1 GiB | 1.00 GiB |

- **Average bits:** the recipes compress the linear layers. In Qwen3-8B these hold 84.8% of the parameters; the rest keeps 16 bits. A "4-bit" model therefore has 5.8 bits on average.
- **Checked:** for 8 bits the formula gives 8.79 GiB and vLLM reported 8.80. For 4 bits it gives 5.55 GiB, and a [published checkpoint](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16) has 5.68, because the formula leaves out the scale factors.
- **Not checked:** the engine and the buffer are rules of thumb. Test with your real prompts before you choose a GPU.

## Development

`make check` runs the formatter, Ruff, Pyrefly, Skylos and the tests. It needs no GPU and no PyTorch. The project uses Python 3.14 and supports 3.12 and newer. `make help` lists all commands.

| Path | Content |
| --- | --- |
| `compression_demo/planner.py` | the estimate and the choice of recipe and GPU |
| `compression_demo/recipes.py` | the three recipes and the vLLM command |
| `compression_demo/evals.py` | the four checks and the verdict |
| `compression_demo/gpu_benchmarks.py` | speed and memory on your GPU |

License: [MIT](LICENSE).
