# Converting from LeRobot v3 to v2

## Setup

### 1. Create and Activate Virtual Environment
```bash
uv venv
source .venv/bin/activate
uv pip install -e . --verbose
```

### 2. Run Conversion Script

Inside the uv environment, run:
```bash
python convert_v3_to_v2.py --repo-id BobShan/double_folding_towel_v3.0
```

> **Note:** You may need to install lerobot with `GIT_LFS_SKIP_SMUDGE=1`:
> 
> ```bash
> GIT_LFS_SKIP_SMUDGE=1 uv pip install "lerobot @ git+https://github.com/huggingface/lerobot.git@c75455a6de5c818fa1bb69fb2d92423e86c70475"
> ```

## Converting local LeRobot v0.3.0 to v2.1 (GR00T-ready layout)

This repo also provides a local-format converter:

```bash
uv run --project scripts/lerobot_conversion \
  python scripts/lerobot_conversion/convert_v030_to_v21.py \
  --src demo_data/data_lerobot \
  --dst demo_data/data_lerobot_v21 \
  --force
```

If you want VS Code-friendly video output, transcode to H.264 during conversion:

```bash
uv run --project scripts/lerobot_conversion \
  python scripts/lerobot_conversion/convert_v030_to_v21.py \
  --src demo_data/data_lerobot \
  --dst demo_data/data_lerobot_v21_h264 \
  --transcode-h264 \
  --h264-crf 18 \
  --h264-preset fast \
  --force
```

Optional custom modality slicing:

```bash
uv run --project scripts/lerobot_conversion \
  python scripts/lerobot_conversion/convert_v030_to_v21.py \
  --src demo_data/data_lerobot \
  --dst demo_data/data_lerobot_v21 \
  --state-groups "q_left:0:7,dq_left:7:14,q_right:14:21,dq_right:21:28,gripper:28:30,ee_left:30:37,ee_right:37:44" \
  --action-groups "q_left:0:7,dq_left:7:14,q_right:14:21,dq_right:21:28,gripper:28:30" \
  --force
```
