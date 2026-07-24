#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../.."

: "${HF_TOKEN:?set HF_TOKEN (see .env.example); Llama-3.2 is gated}"
if [ -z "${HF_HOME:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then
    HF_HOME=/workspace/huggingface
  else
    HF_HOME="$HOME/hf-cache"
  fi
fi
export HF_HOME
mkdir -p "$HF_HOME"

echo "HF_HOME=$HF_HOME"

uv run python scripts/setup/install_models.py
