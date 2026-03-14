#!/bin/bash
# ==================================================================
# Pull all benchmark models into the Ollama container.
#
# Usage:
#   # Make sure the ollama container is running first:
#   docker compose up -d ollama
#
#   # Then pull all models:
#   bash docker/setup_ollama_models.sh
# ==================================================================

set -euo pipefail

MODELS=(
    "llama3.1:8b"
    "mistral:7b"
    "qwen2.5:7b"
    "gemma2:9b"
    "phi3.5:3.8b"
)

CONTAINER="graphrag-bench-ollama"

echo "Pulling ${#MODELS[@]} models into Ollama..."

for MODEL in "${MODELS[@]}"; do
    echo ""
    echo "── Pulling: ${MODEL} ──"
    docker exec "${CONTAINER}" ollama pull "${MODEL}"
    echo "  Done: ${MODEL}"
done

echo ""
echo "All models pulled. Verifying:"
docker exec "${CONTAINER}" ollama list
