#!/bin/bash
# ==================================================================
# Run the full benchmark across multiple models using vLLM.
#
# Since vLLM serves one model at a time, this script:
#   1. Starts vLLM with a model
#   2. Waits for it to be ready
#   3. Runs the benchmark for that model
#   4. Stops vLLM
#   5. Repeats for the next model
#
# Usage (run from the benchmark root directory):
#   # On the GPU server:
#   bash docker/run_vllm_benchmark.sh
#
#   # Or from your local machine pointing at the server:
#   GPU_SERVER=user@gpu-server bash docker/run_vllm_benchmark.sh
# ==================================================================

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────

# HuggingFace models to benchmark (vLLM uses HF model IDs)
# Round 2: newer models (2025-2026 releases)
MODELS=(
    "Qwen/Qwen3-8B"
    "internlm/internlm3-8b-instruct"
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    "google/gemma-3-12b-it"
    "CohereLabs/c4ai-command-r7b-12-2024"
)

# Remote server (empty = run locally)
GPU_SERVER="${GPU_SERVER:-}"

# vLLM settings
VLLM_PORT=8000
PARALLEL=8    # concurrent requests
HF_TOKEN="${HF_TOKEN:-}"

# Benchmark settings
STRATEGIES="naive schema_in_prompt ollama_constrained few_shot"
REPEAT=1

# ── Helper functions ──────────────────────────────────────────────

run_on_server() {
    if [ -n "$GPU_SERVER" ]; then
        ssh "$GPU_SERVER" "$@"
    else
        eval "$@"
    fi
}

wait_for_vllm() {
    local url="http://localhost:${VLLM_PORT}/v1/models"
    if [ -n "$GPU_SERVER" ]; then
        url="http://${GPU_SERVER%%@*}:${VLLM_PORT}/v1/models"
        # If GPU_SERVER has user@host format, extract host
        local host="${GPU_SERVER#*@}"
        url="http://${host}:${VLLM_PORT}/v1/models"
    fi

    echo "Waiting for vLLM to be ready..."
    for i in $(seq 1 120); do
        if curl -s "$url" > /dev/null 2>&1; then
            echo "vLLM is ready (took ${i}s)"
            return 0
        fi
        sleep 1
    done
    echo "ERROR: vLLM failed to start within 120s"
    return 1
}

get_vllm_url() {
    if [ -n "$GPU_SERVER" ]; then
        local host="${GPU_SERVER#*@}"
        echo "http://${host}:${VLLM_PORT}"
    else
        echo "http://localhost:${VLLM_PORT}"
    fi
}

# ── Main loop ─────────────────────────────────────────────────────

echo "============================================================"
echo "  GraphRAG Extraction Benchmark — vLLM Multi-Model Runner"
echo "============================================================"
echo "  Models:   ${#MODELS[@]}"
echo "  Parallel: ${PARALLEL}"
echo "  Server:   ${GPU_SERVER:-localhost}"
echo "============================================================"

VLLM_URL=$(get_vllm_url)

for MODEL in "${MODELS[@]}"; do
    echo ""
    echo "────────────────────────────────────────────────────────"
    echo "  Starting: ${MODEL}"
    echo "────────────────────────────────────────────────────────"

    # Start vLLM container with this model
    run_on_server "cd $(pwd)/docker && MODEL='${MODEL}' HF_TOKEN='${HF_TOKEN}' docker compose up -d vllm"

    # Wait for model to load
    if ! wait_for_vllm; then
        echo "Skipping ${MODEL}"
        run_on_server "cd $(pwd)/docker && docker compose down vllm"
        continue
    fi

    # Run benchmark
    # The model name in vLLM is the HF ID itself
    python run_experiment.py \
        --backend vllm \
        --vllm-url "${VLLM_URL}" \
        --models "${MODEL}" \
        --strategies ${STRATEGIES} \
        --parallel "${PARALLEL}" \
        --repeat "${REPEAT}" \
        ${GPU_SERVER:+--gpu-ssh "${GPU_SERVER}"}

    # Stop vLLM to free GPU for next model
    run_on_server "cd $(pwd)/docker && docker compose down vllm"
    echo "Stopped vLLM for ${MODEL}"

    # Brief pause for GPU memory cleanup
    sleep 5
done

echo ""
echo "============================================================"
echo "  Benchmark complete! Results in ./results/"
echo "============================================================"
