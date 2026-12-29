.DEFAULT_GOAL := help

# Change these on the command line, for example: make plan HARDWARE=hopper CONTEXT=8192
PRESET      ?= qwen3-8b
SCHEME      ?= w4a16
HARDWARE    ?= ampere
CONTEXT     ?= 4096
CONCURRENCY ?= 4
MODEL       ?= Qwen/Qwen3-8B
ALGORITHM   ?= gptq-w4a16
ARGS        ?=

DEMO := uv run --locked python demo.py
# The folder that `quantize` writes to when it gets no --output-dir.
SUFFIX_gptq-w4a16  := W4A16
SUFFIX_rtn-w8a16   := W8A16
SUFFIX_fp8-dynamic := FP8-Dynamic
COMPRESSED ?= outputs/$(notdir $(MODEL))-$(SUFFIX_$(ALGORITHM))

.PHONY: help setup format lint types scan test check \
	plan estimate serve-bench-plan \
	install-compression quantize install-serving serve-command install-quality quality-eval \
	gpu-bench gpu-bench-vllm

help: ## List the targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9_-]+:.*## / {printf "  %-20s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the tool and the check tools, without PyTorch
	uv sync --locked

plan: ## Choose a recipe and list the GPUs with enough memory
	$(DEMO) plan --model-preset $(PRESET) --hardware $(HARDWARE) \
		--context $(CONTEXT) --concurrency $(CONCURRENCY) $(ARGS)

estimate: ## Estimate the GPU memory of one number format
	$(DEMO) estimate --model-preset $(PRESET) --scheme $(SCHEME) \
		--context $(CONTEXT) --concurrency $(CONCURRENCY) $(ARGS)

install-compression: ## GPU: install LLM Compressor and the quality checks
	uv sync --locked --inexact --group compression

quantize: ## GPU: compress MODEL with the recipe ALGORITHM
	$(DEMO) quantize --algorithm $(ALGORITHM) --model $(MODEL) $(ARGS)

install-serving: ## GPU: install vLLM in .venv-vllm
	uv venv --python 3.12 --clear .venv-vllm
	uv pip install --python .venv-vllm/bin/python "vllm==0.23.0"

serve-command: ## Print the vLLM command for the compressed model
	@$(DEMO) serve-command --algorithm $(ALGORITHM) --model-path $(COMPRESSED) \
		--max-model-len $(CONTEXT) $(ARGS)

install-quality: ## GPU: install only the quality checks
	uv sync --locked --inexact --group quality

quality-eval: ## GPU: compare the compressed model with the original
	$(DEMO) quality-eval --base-model $(MODEL) --compressed-model $(COMPRESSED) \
		--output-json $(COMPRESSED)-quality.json $(ARGS)

serve-bench-plan: ## Print the commands for a speed comparison in vLLM
	@$(DEMO) benchmark-plan --model $(MODEL) $(ARGS)

gpu-bench: ## GPU: measure the original models in PyTorch
	$(DEMO) gpu-benchmark --variants bf16 --kernels sdpa,eager $(ARGS)

gpu-bench-vllm: ## GPU with 24 GB: measure 16-bit and FP8 weights in vLLM
	PATH="$(CURDIR)/.venv-vllm/bin:$$PATH" .venv-vllm/bin/python demo.py gpu-benchmark \
		--variants bf16,fp8-dynamic,fp8-dynamic-kv --kernels vllm \
		--vllm-gpu-memory-utilization 0.92 $(ARGS)

format: ## Format the code and apply safe fixes
	uv run --locked ruff format .
	uv run --locked ruff check --fix .

lint: ## Check formatting and lint rules
	uv run --locked ruff format --check .
	uv run --locked ruff check .

types: ## Check types
	uv run --locked pyrefly check

scan: ## Look for vulnerabilities, secrets and unused code
	SKYLOS_NO_TELEMETRY=1 uv run --locked skylos . -a --gate --no-upload --no-clipboard --format concise

test: ## Run the tests
	uv run --locked pytest -q

check: lint types scan test ## Run all checks
