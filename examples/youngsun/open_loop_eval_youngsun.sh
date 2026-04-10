set -euo pipefail

DATASET_PATH="${DATASET_PATH:-examples/youngsun/data_lerobot_v21}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-YOUNGSUN}"
MODEL_PATH="${MODEL_PATH:-/tmp/youngsun_finetune/checkpoint-10000}"
TRAJ_IDS="${TRAJ_IDS:-0}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
STEPS="${STEPS:-400}"
SAVE_PLOT_PATH="${SAVE_PLOT_PATH:-examples/youngsun/open_loop_eval_traj_0.jpeg}"

uv run python gr00t/eval/open_loop_eval.py \
  --dataset-path "${DATASET_PATH}" \
  --embodiment-tag "${EMBODIMENT_TAG}" \
  --model-path "${MODEL_PATH}" \
  --traj-ids "${TRAJ_IDS}" \
  --action-horizon "${ACTION_HORIZON}" \
  --steps "${STEPS}" \
  --save-plot-path "${SAVE_PLOT_PATH}"
