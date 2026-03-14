#!/bin/bash
# ==================================================================
# Run the GraphRAG benchmark across multiple models on a remote
# GPU server via SSH tunnel.
#
# Architecture:
#   Local machine ──SSH tunnel──> Remote GPU server (Docker + vLLM)
#   Port 8000 forwarded: localhost:8000 → remote:8000
#
# The script SSHs into the remote to manage Docker containers,
# then runs the benchmark locally (which hits localhost:8000
# through the tunnel).
#
# Prerequisites:
#   - SSH tunnel already open:
#       ssh user@your-gpu-server -L 8000:localhost:8000
#     (run in a separate terminal)
#   - vLLM image pulled on the remote server
#   - HuggingFace cache mounted at ~/.cache/huggingface on remote
#   - Python environment with benchmark deps activated locally
#
# Usage:
#   bash run_all_models.sh                    # run all models
#   bash run_all_models.sh --models 1,2,3,4   # run models by index
#   bash run_all_models.sh --skip-to 1        # skip Qwen (already done)
#   HF_TOKEN=hf_xxx bash run_all_models.sh    # with HuggingFace token for Llama
# ==================================================================

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────

REMOTE="${REMOTE:-user@your-gpu-server}"
VLLM_IMAGE="vllm/vllm-openai:v0.15.1"
VLLM_PORT=8000
CONTAINER_NAME="vllm-benchmark"
PARALLEL=8
MAX_MODEL_LEN=4096
HF_TOKEN="${HF_TOKEN:-}"  # needed for gated models (Llama 3.1)

# Models to benchmark (requires NVIDIA driver 550+ / CUDA 12.4+)
# Gated models require HF_TOKEN with approved access
#
# ── Round 1 (completed) ──
# MODELS_R1=(
#     "Qwen/Qwen2.5-7B-Instruct"
#     "meta-llama/Llama-3.1-8B-Instruct"
#     "mistralai/Mistral-7B-Instruct-v0.3"
#     "google/gemma-2-9b-it"
# )
#
# ── Round 2 (new models, 2025-2026 releases) ──
MODELS=(
    "Qwen/Qwen3-8B"
    "internlm/internlm3-8b-instruct"
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    "google/gemma-3-12b-it"
    "CohereLabs/c4ai-command-r7b-12-2024"
)

# ── Parse arguments ───────────────────────────────────────────────

SKIP_TO=0
SELECTED_INDICES=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --models)
            SELECTED_INDICES="$2"; shift 2 ;;
        --skip-to)
            SKIP_TO="$2"; shift 2 ;;
        --parallel)
            PARALLEL="$2"; shift 2 ;;
        --remote)
            REMOTE="$2"; shift 2 ;;
        --help)
            echo "Usage: bash run_all_models.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --models 0,2,3    Run only these model indices"
            echo "  --skip-to N       Skip first N models"
            echo "  --parallel N      Concurrent requests (default: 8)"
            echo "  --remote USER@IP  Remote server (default: \$REMOTE env var)"
            echo ""
            echo "Available models:"
            for i in "${!MODELS[@]}"; do
                echo "  [$i] ${MODELS[$i]}"
            done
            exit 0 ;;
        *)
            echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ── Helper functions ──────────────────────────────────────────────

log() { echo "$(date +%H:%M:%S) $*"; }

remote() {
    ssh -o ConnectTimeout=10 "$REMOTE" "$@"
}

stop_container() {
    log "Stopping container ${CONTAINER_NAME}..."
    remote "docker stop ${CONTAINER_NAME} 2>/dev/null || true"
    remote "docker rm ${CONTAINER_NAME} 2>/dev/null || true"
    sleep 3  # let GPU memory clear
}

start_vllm() {
    local model="$1"
    log "Starting vLLM with: ${model}"

    # Build optional HF token env var for gated models (Llama etc.)
    local hf_env=""
    if [ -n "$HF_TOKEN" ]; then
        hf_env="-e HUGGING_FACE_HUB_TOKEN=${HF_TOKEN}"
    fi

    # Reduce max-model-len for large models (Gemma 3 12B ~23.5GB)
    local model_len=${MAX_MODEL_LEN}
    if [[ "${model}" == *"gemma-3-12b"* ]]; then
        model_len=2048
        log "  (Using reduced max-model-len=${model_len} for 12B model on 24GB GPU)"
    fi

    remote "docker run -d \
        --name ${CONTAINER_NAME} \
        --gpus all \
        --ipc=host \
        -v ~/.cache/huggingface:/root/.cache/huggingface \
        ${hf_env} \
        -p ${VLLM_PORT}:${VLLM_PORT} \
        ${VLLM_IMAGE} \
        --model '${model}' \
        --max-model-len ${model_len} \
        --enable-prefix-caching \
        --port ${VLLM_PORT}"
}

wait_for_ready() {
    local model="$1"
    local max_wait=300  # 5 minutes (model download can be slow)
    log "Waiting for vLLM to load ${model}..."

    for i in $(seq 1 ${max_wait}); do
        # Check via the SSH tunnel (localhost:8000)
        if curl -s "http://localhost:${VLLM_PORT}/v1/models" 2>/dev/null | grep -q "id"; then
            log "vLLM ready (${i}s)"
            return 0
        fi

        # Check if container died
        if ! remote "docker ps -q -f name=${CONTAINER_NAME}" | grep -q .; then
            log "ERROR: Container exited. Logs:"
            remote "docker logs ${CONTAINER_NAME} 2>&1 | tail -30"
            return 1
        fi

        # Progress indicator every 30s
        if (( i % 30 == 0 )); then
            log "  Still loading... (${i}s)"
        fi
        sleep 1
    done

    log "ERROR: vLLM failed to start within ${max_wait}s"
    remote "docker logs ${CONTAINER_NAME} 2>&1 | tail -30"
    return 1
}

run_benchmark() {
    local model="$1"
    log "Running benchmark for: ${model}"

    python run_experiment.py \
        --backend vllm \
        --vllm-url "http://localhost:${VLLM_PORT}" \
        --models "${model}" \
        --parallel "${PARALLEL}" \
        --no-gpu-monitor
}

# ── Determine which models to run ─────────────────────────────────

INDICES_TO_RUN=()
if [ -n "$SELECTED_INDICES" ]; then
    IFS=',' read -ra INDICES_TO_RUN <<< "$SELECTED_INDICES"
else
    for i in "${!MODELS[@]}"; do
        if (( i >= SKIP_TO )); then
            INDICES_TO_RUN+=("$i")
        fi
    done
fi

# ── Pre-flight checks ────────────────────────────────────────────

log "============================================================"
log "  GraphRAG Extraction Benchmark — Multi-Model Runner"
log "============================================================"
log "  Remote:   ${REMOTE}"
log "  Image:    ${VLLM_IMAGE}"
log "  Parallel: ${PARALLEL}"
log "  Models to run:"
for idx in "${INDICES_TO_RUN[@]}"; do
    log "    [${idx}] ${MODELS[$idx]}"
done
log "============================================================"

# Verify SSH connectivity
if ! remote "echo ok" > /dev/null 2>&1; then
    log "ERROR: Cannot SSH to ${REMOTE}"
    log "Make sure your SSH tunnel is open in another terminal:"
    log "  ssh ${REMOTE} -L 8000:localhost:8000"
    exit 1
fi

# Verify tunnel (port 8000 forwarded)
# This may fail if no container is running yet — that's OK
log "SSH connection verified"

# ── Main loop ─────────────────────────────────────────────────────

TOTAL=${#INDICES_TO_RUN[@]}
COMPLETED=0
FAILED=()
SUCCEEDED=()
START_TIME=$(date +%s)

for idx in "${INDICES_TO_RUN[@]}"; do
    MODEL="${MODELS[$idx]}"
    COMPLETED=$((COMPLETED + 1))

    echo ""
    log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    log "  Model ${COMPLETED}/${TOTAL}: ${MODEL}"
    log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # Stop any existing container
    stop_container

    # Start fresh container with this model
    if ! start_vllm "${MODEL}"; then
        log "ERROR: Failed to start container for ${MODEL}"
        FAILED+=("${MODEL}")
        continue
    fi

    # Wait for model to load
    if ! wait_for_ready "${MODEL}"; then
        log "Skipping ${MODEL} (failed to load)"
        FAILED+=("${MODEL}")
        stop_container
        continue
    fi

    # Run the benchmark
    if run_benchmark "${MODEL}"; then
        log "Completed: ${MODEL}"
        SUCCEEDED+=("${MODEL}")
    else
        log "ERROR: Benchmark failed for ${MODEL}"
        FAILED+=("${MODEL}")
    fi

    # Stop container to free GPU for next model
    stop_container
done

# ── Summary ───────────────────────────────────────────────────────

END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))
ELAPSED_MIN=$(( ELAPSED / 60 ))

echo ""
log "============================================================"
log "  BENCHMARK COMPLETE"
log "============================================================"
log "  Total time:  ${ELAPSED_MIN}m ${ELAPSED}s"
log "  Succeeded:   ${#SUCCEEDED[@]}/${TOTAL}"

if [ ${#SUCCEEDED[@]} -gt 0 ]; then
    for m in "${SUCCEEDED[@]}"; do
        log "    ✓ ${m}"
    done
fi

if [ ${#FAILED[@]} -gt 0 ]; then
    log "  Failed:      ${#FAILED[@]}/${TOTAL}"
    for m in "${FAILED[@]}"; do
        log "    ✗ ${m}"
    done
fi

log ""
log "  Results: ./results/"
log "============================================================"
