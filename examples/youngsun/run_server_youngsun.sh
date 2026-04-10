set -x -euo pipefail

MODEL_PATH="${MODEL_PATH:-checkpoints/checkpoint-2000-eef}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-YOUNGSUN}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5555}"

uv run python gr00t/eval/run_gr00t_server.py \
  --model-path "${MODEL_PATH}" \
  --embodiment-tag "${EMBODIMENT_TAG}" \
  --host "${HOST}" \
  --port "${PORT}"
