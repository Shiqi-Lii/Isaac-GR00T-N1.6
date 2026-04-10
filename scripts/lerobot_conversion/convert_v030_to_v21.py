"""Convert local LeRobot v0.3.0 datasets into LeRobot v2.1 layout for GR00T training.

This script is intended for datasets that look like:

- `meta/info.json` with `"codebase_version": "v0.3.0"`
- data files in `data/chunk-xxx/file-yyy.parquet`
- optional video files referenced by feature-level `video_path`

The converter writes a new dataset directory with:

- per-episode parquet files: `data/chunk-xxx/episode_yyyyyy.parquet`
- v2-style metadata files:
  - `meta/info.json`
  - `meta/episodes.jsonl`
  - `meta/tasks.jsonl` (with required `task` field)
  - `meta/modality.json`
  - copied `meta/stats.json` (and `relative_stats.json` if present)
- per-episode videos:
  - `videos/chunk-xxx/<original_video_key>/episode_yyyyyy.mp4`
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


V030 = "v0.3.0"
V21 = "v2.1"

TARGET_DATA_TEMPLATE = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
TARGET_VIDEO_TEMPLATE = (
    "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
)

META_DIR = "meta"
INFO_FILE = "info.json"
EPISODES_FILE = "episodes.jsonl"
TASKS_FILE = "tasks.jsonl"
MODALITY_FILE = "modality.json"
STATS_FILE = "stats.json"
RELATIVE_STATS_FILE = "relative_stats.json"


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)
        f.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_task_text(task_row: dict[str, Any]) -> str:
    for key in ("task", "instruction", "task_id"):
        val = task_row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    idx = task_row.get("task_index", "unknown")
    return f"task_{idx}"


def parse_group_spec(spec: str | None, dim: int, label: str) -> dict[str, dict[str, int]] | None:
    if spec is None:
        return None

    parsed: dict[str, dict[str, int]] = {}
    spans: list[tuple[int, int, str]] = []
    items = [item.strip() for item in spec.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{label} group spec is empty")

    for item in items:
        parts = item.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid {label} group segment '{item}'. Expected 'name:start:end'.")
        name, start_str, end_str = parts
        start = int(start_str)
        end = int(end_str)
        if start < 0 or end <= start:
            raise ValueError(f"Invalid range in {label} group '{item}'.")
        if end > dim:
            raise ValueError(
                f"{label} group '{name}:{start}:{end}' exceeds dim={dim}. "
                f"Please adjust --{label}-groups."
            )
        if name in parsed:
            raise ValueError(f"Duplicate {label} group name: {name}")
        parsed[name] = {"start": start, "end": end}
        spans.append((start, end, name))

    spans.sort(key=lambda x: x[0])
    for i in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[i - 1]
        curr_start, _curr_end, curr_name = spans[i]
        if curr_start < prev_end:
            raise ValueError(
                f"{label} groups overlap: '{prev_name}' [{prev_start}, {prev_end}) and "
                f"'{curr_name}' [{curr_start}, ...)"
            )
    return parsed


def default_state_groups(state_dim: int) -> dict[str, dict[str, int]]:
    # Known layout for demo_data/data_lerobot in this repo.
    if state_dim == 44:
        return {
            "q_left": {"start": 0, "end": 7},
            "dq_left": {"start": 7, "end": 14},
            "q_right": {"start": 14, "end": 21},
            "dq_right": {"start": 21, "end": 28},
            "gripper": {"start": 28, "end": 30},
            "ee_left": {"start": 30, "end": 37},
            "ee_right": {"start": 37, "end": 44},
        }

    return {"state": {"start": 0, "end": state_dim}}


def default_action_groups(action_dim: int) -> dict[str, dict[str, int]]:
    # Known layout for demo_data/data_lerobot in this repo.
    if action_dim == 30:
        return {
            "q_left": {"start": 0, "end": 7},
            "dq_left": {"start": 7, "end": 14},
            "q_right": {"start": 14, "end": 21},
            "dq_right": {"start": 21, "end": 28},
            "gripper": {"start": 28, "end": 30},
        }

    return {"action": {"start": 0, "end": action_dim}}


def sanitize_alias(name: str) -> str:
    alias = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    return alias or "video"


def build_video_aliases(video_feature_keys: list[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    used: set[str] = set()
    for feature_key in video_feature_keys:
        base = sanitize_alias(feature_key.split(".")[-1])
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        aliases[feature_key] = candidate
        used.add(candidate)
    return aliases


def build_format_kwargs(
    episode_row: dict[str, Any], episode_chunk: int, video_key: str | None = None
):
    kwargs: dict[str, Any] = {}
    for key, val in episode_row.items():
        if isinstance(val, (int, float, str)):
            kwargs[key] = val
    kwargs.setdefault("episode_index", int(episode_row["episode_index"]))
    kwargs.setdefault("episode_chunk", episode_chunk)
    kwargs.setdefault("chunk_index", int(episode_row.get("chunk_index", 0)))
    kwargs.setdefault("file_index", int(episode_row.get("file_index", 0)))
    if video_key is not None:
        kwargs.setdefault("video_key", video_key)
    return kwargs


def extract_episode_table(
    table: pa.Table, episode_index: int, episode_row: dict[str, Any]
) -> pa.Table:
    if "episode_index" in table.column_names:
        mask = pc.equal(table["episode_index"], pa.scalar(episode_index))
        episode_table = table.filter(mask)
    elif (
        "index" in table.column_names
        and "start_index" in episode_row
        and "end_index" in episode_row
    ):
        start = int(episode_row["start_index"])
        end = int(episode_row["end_index"])
        ge = pc.greater_equal(table["index"], pa.scalar(start))
        le = pc.less_equal(table["index"], pa.scalar(end))
        episode_table = table.filter(pc.and_(ge, le))
    else:
        raise ValueError(
            "Cannot split episode data: source parquet does not contain 'episode_index', "
            "and metadata does not provide usable start/end indices."
        )

    if episode_table.num_rows == 0:
        raise ValueError(
            f"No rows extracted for episode {episode_index}. "
            "Please verify episodes.jsonl and source parquet alignment."
        )
    return episode_table


def normalize_numeric_sequence_columns(table: pa.Table, episode_index: int) -> pa.Table:
    """Convert string-encoded numeric arrays into list<float32> columns.

    Some v0.3.0 datasets store `observation.state`/`action` as JSON strings in parquet.
    GR00T expects these to be numerical arrays, so we normalize them during conversion.
    """

    for column_name in ("observation.state", "action"):
        if column_name not in table.column_names:
            continue

        values = table[column_name].to_pylist()
        first_non_none = next((v for v in values if v is not None), None)
        if first_non_none is None:
            continue

        # Already numeric list-like, or JSON string that needs parsing.
        if not isinstance(first_non_none, (str, list, tuple, np.ndarray)):
            continue

        converted: list[list[float] | None] = []
        for row_idx, val in enumerate(values):
            if val is None:
                converted.append(None)
                continue

            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON sequence in column '{column_name}', "
                        f"episode={episode_index}, row={row_idx}."
                    ) from exc
            elif isinstance(val, (list, tuple, np.ndarray)):
                parsed = val
            else:
                raise ValueError(
                    f"Unsupported value type in column '{column_name}': {type(val)} "
                    f"(episode={episode_index}, row={row_idx})."
                )

            converted.append(np.asarray(parsed, dtype=np.float32).tolist())

        converted_array = pa.array(converted, type=pa.list_(pa.float32()))
        col_idx = table.schema.get_field_index(column_name)
        table = table.set_column(col_idx, column_name, converted_array)

    return table


def transcode_video_to_h264(
    src_path: Path,
    dst_path: Path,
    crf: int,
    preset: str,
    episode_index: int,
    video_feature_key: str,
) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-c:a",
        "copy",
        str(dst_path),
    ]
    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr_tail = "\n".join(exc.stderr.strip().splitlines()[-12:])
        raise RuntimeError(
            f"ffmpeg failed for episode={episode_index}, key='{video_feature_key}', "
            f"src='{src_path}'.\n{stderr_tail}"
        ) from exc


def convert(
    src: Path,
    dst: Path,
    chunks_size: int,
    force: bool,
    state_groups_spec: str | None,
    action_groups_spec: str | None,
    transcode_h264: bool,
    h264_crf: int,
    h264_preset: str,
) -> None:
    src_meta = src / META_DIR
    src_info_path = src_meta / INFO_FILE
    src_episodes_path = src_meta / EPISODES_FILE
    src_tasks_path = src_meta / TASKS_FILE
    src_stats_path = src_meta / STATS_FILE
    src_relative_stats_path = src_meta / RELATIVE_STATS_FILE

    if not src_info_path.exists():
        raise FileNotFoundError(f"Missing source metadata file: {src_info_path}")
    if not src_episodes_path.exists():
        raise FileNotFoundError(f"Missing source metadata file: {src_episodes_path}")
    if not src_tasks_path.exists():
        raise FileNotFoundError(f"Missing source metadata file: {src_tasks_path}")

    if dst.exists():
        if not force:
            raise FileExistsError(
                f"Target directory already exists: {dst}. Use --force to overwrite."
            )
        logging.info("--force enabled: removing existing target %s", dst)
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    src_info = read_json(src_info_path)
    source_version = src_info.get("codebase_version", "unknown")
    if source_version != V030:
        raise ValueError(
            f"Expected source codebase_version '{V030}', got '{source_version}'. "
            "This converter is dedicated to v0.3.0-style datasets."
        )

    src_episodes = sorted(read_jsonl(src_episodes_path), key=lambda row: int(row["episode_index"]))
    src_tasks = sorted(read_jsonl(src_tasks_path), key=lambda row: int(row["task_index"]))
    if not src_episodes:
        raise ValueError("No episodes found in source episodes.jsonl.")
    if not src_tasks:
        raise ValueError("No tasks found in source tasks.jsonl.")

    features = src_info.get("features", {})
    if "observation.state" not in features or "action" not in features:
        raise ValueError(
            "Source info.json must include features for 'observation.state' and 'action'."
        )

    state_shape = features["observation.state"].get("shape", [])
    action_shape = features["action"].get("shape", [])
    if not state_shape or not action_shape:
        raise ValueError("Source state/action shapes are missing in info.json.")
    state_dim = int(state_shape[0])
    action_dim = int(action_shape[0])

    state_groups = parse_group_spec(state_groups_spec, state_dim, "state") or default_state_groups(
        state_dim
    )
    action_groups = parse_group_spec(
        action_groups_spec, action_dim, "action"
    ) or default_action_groups(action_dim)

    logging.info("State groups: %s", state_groups)
    logging.info("Action groups: %s", action_groups)

    task_index_to_text: dict[int, str] = {}
    for task_row in src_tasks:
        idx = int(task_row["task_index"])
        task_index_to_text[idx] = normalize_task_text(task_row)

    dst_tasks = [
        {"task_index": idx, "task": task_index_to_text[idx]}
        for idx in sorted(task_index_to_text.keys())
    ]
    write_jsonl(dst / META_DIR / TASKS_FILE, dst_tasks)

    video_feature_keys = [
        key
        for key, cfg in features.items()
        if isinstance(cfg, dict) and cfg.get("dtype") == "video"
    ]
    video_aliases = build_video_aliases(video_feature_keys)
    if transcode_h264 and video_feature_keys and shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg is not available in PATH. Please install ffmpeg or run without --transcode-h264."
        )

    episode_actual_lengths: dict[int, int] = {}
    episode_task_indices: dict[int, int | None] = {}

    for row in src_episodes:
        episode_index = int(row["episode_index"])
        episode_chunk = episode_index // chunks_size
        episode_task_indices[episode_index] = (
            int(row["task_index"]) if row.get("task_index") is not None else None
        )

        data_template = src_info["data_path"]
        data_kwargs = build_format_kwargs(row, episode_chunk)
        try:
            source_data_rel = data_template.format(**data_kwargs)
        except KeyError as exc:
            raise KeyError(
                f"Missing placeholder {exc} while formatting source data_path '{data_template}' "
                f"for episode {episode_index}."
            ) from exc

        source_data_path = src / source_data_rel
        if not source_data_path.exists():
            raise FileNotFoundError(f"Source parquet not found: {source_data_path}")

        full_table = pq.read_table(source_data_path)
        episode_table = extract_episode_table(full_table, episode_index, row)
        episode_table = normalize_numeric_sequence_columns(episode_table, episode_index)
        episode_actual_lengths[episode_index] = episode_table.num_rows

        expected_length = int(row.get("length", episode_table.num_rows))
        if expected_length != episode_table.num_rows:
            logging.warning(
                "Episode %d length mismatch: metadata=%d, actual=%d. Using actual length.",
                episode_index,
                expected_length,
                episode_table.num_rows,
            )

        target_data_path = dst / TARGET_DATA_TEMPLATE.format(
            episode_chunk=episode_chunk,
            episode_index=episode_index,
        )
        target_data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(episode_table, target_data_path)

        for video_feature_key in video_feature_keys:
            video_cfg = features.get(video_feature_key, {})
            source_video_template = video_cfg.get("video_path")
            if not source_video_template:
                logging.warning(
                    "Video feature '%s' has no source video_path in info.json; skipping video copy.",
                    video_feature_key,
                )
                continue

            video_kwargs = build_format_kwargs(row, episode_chunk, video_key=video_feature_key)
            try:
                source_video_rel = source_video_template.format(**video_kwargs)
            except KeyError as exc:
                raise KeyError(
                    f"Missing placeholder {exc} while formatting source video_path "
                    f"'{source_video_template}' for episode {episode_index}."
                ) from exc

            source_video_path = src / source_video_rel
            if not source_video_path.exists():
                logging.warning(
                    "Source video missing for episode %d, key '%s': %s",
                    episode_index,
                    video_feature_key,
                    source_video_path,
                )
                continue

            target_video_path = dst / TARGET_VIDEO_TEMPLATE.format(
                episode_chunk=episode_chunk,
                video_key=video_feature_key,
                episode_index=episode_index,
            )
            target_video_path.parent.mkdir(parents=True, exist_ok=True)
            if transcode_h264:
                transcode_video_to_h264(
                    source_video_path,
                    target_video_path,
                    crf=h264_crf,
                    preset=h264_preset,
                    episode_index=episode_index,
                    video_feature_key=video_feature_key,
                )
            else:
                shutil.copy2(source_video_path, target_video_path)

    dst_episodes: list[dict[str, Any]] = []
    for row in src_episodes:
        episode_index = int(row["episode_index"])
        task_index = episode_task_indices.get(episode_index)
        if task_index is not None:
            task_text = task_index_to_text.get(task_index, f"task_{task_index}")
            tasks = [task_text]
        else:
            tasks = [""]
        dst_episodes.append(
            {
                "episode_index": episode_index,
                "tasks": tasks,
                "length": int(episode_actual_lengths[episode_index]),
            }
        )
    write_jsonl(dst / META_DIR / EPISODES_FILE, dst_episodes)

    modality_payload: dict[str, Any] = {
        "state": state_groups,
        "action": action_groups,
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
            "human.action.task_description": {"original_key": "task_index"},
        },
    }
    if video_feature_keys:
        modality_payload["video"] = {
            video_aliases[feature_key]: {"original_key": feature_key}
            for feature_key in video_feature_keys
        }
    write_json(dst / META_DIR / MODALITY_FILE, modality_payload)

    dst_info = deepcopy(src_info)
    dst_info["codebase_version"] = V21
    dst_info["chunks_size"] = chunks_size
    dst_info["data_path"] = TARGET_DATA_TEMPLATE
    dst_info["video_path"] = TARGET_VIDEO_TEMPLATE if video_feature_keys else None
    dst_info["total_episodes"] = len(dst_episodes)
    dst_info["total_frames"] = sum(ep["length"] for ep in dst_episodes)
    dst_info["total_tasks"] = len(dst_tasks)
    dst_info["total_chunks"] = (
        math.ceil(dst_info["total_episodes"] / chunks_size) if dst_info["total_episodes"] > 0 else 0
    )
    dst_info["total_videos"] = dst_info["total_episodes"] * len(video_feature_keys)
    dst_info["splits"] = {"train": f"0:{dst_info['total_episodes']}"}

    for feature_key, feature_cfg in dst_info.get("features", {}).items():
        if isinstance(feature_cfg, dict) and feature_cfg.get("dtype") == "video":
            feature_cfg.pop("video_path", None)
            if transcode_h264 and isinstance(feature_cfg.get("info"), dict):
                feature_cfg["info"]["video.codec"] = "h264"
                feature_cfg["info"]["video.pix_fmt"] = "yuv420p"
            if transcode_h264:
                feature_cfg["video_codec"] = "h264"
                feature_cfg["video_pix_fmt"] = "yuv420p"

    write_json(dst / META_DIR / INFO_FILE, dst_info)

    if src_stats_path.exists():
        shutil.copy2(src_stats_path, dst / META_DIR / STATS_FILE)
    else:
        logging.warning("Source stats.json not found. Converted dataset may fail normalization.")

    if src_relative_stats_path.exists():
        shutil.copy2(src_relative_stats_path, dst / META_DIR / RELATIVE_STATS_FILE)

    logging.info("Conversion complete: %s -> %s", src, dst)
    logging.info(
        "episodes=%d, frames=%d, videos=%d",
        dst_info["total_episodes"],
        dst_info["total_frames"],
        dst_info["total_videos"],
    )
    logging.info(
        "Generated modality keys: state=%s action=%s video=%s",
        list(state_groups.keys()),
        list(action_groups.keys()),
        list(modality_payload.get("video", {}).keys()),
    )
    if transcode_h264:
        logging.info(
            "Video transcoding enabled: codec=h264, pix_fmt=yuv420p, crf=%d, preset=%s",
            h264_crf,
            h264_preset,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=("Convert a local LeRobot v0.3.0 dataset into v2.1 layout for GR00T training.")
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("demo_data/data_lerobot"),
        help="Source dataset root path (default: demo_data/data_lerobot).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("demo_data/data_lerobot_v21"),
        help="Target dataset root path (default: demo_data/data_lerobot_v21).",
    )
    parser.add_argument(
        "--chunks-size",
        type=int,
        default=1000,
        help="Episode chunk size used by v2.1 data/video file templates.",
    )
    parser.add_argument(
        "--state-groups",
        type=str,
        default=None,
        help=(
            "Optional custom state modality slices. Format: "
            "'name:start:end,name2:start:end'. "
            "Default uses known 44D layout for data_lerobot, otherwise a single full-range group."
        ),
    )
    parser.add_argument(
        "--action-groups",
        type=str,
        default=None,
        help=(
            "Optional custom action modality slices. Format: "
            "'name:start:end,name2:start:end'. "
            "Default uses known 30D layout for data_lerobot, otherwise a single full-range group."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite target directory if it already exists.",
    )
    parser.add_argument(
        "--transcode-h264",
        action="store_true",
        help="Transcode copied videos to H.264 (libx264, yuv420p) during conversion.",
    )
    parser.add_argument(
        "--h264-crf",
        type=int,
        default=18,
        help="H.264 CRF quality when --transcode-h264 is enabled. Lower is higher quality.",
    )
    parser.add_argument(
        "--h264-preset",
        type=str,
        default="fast",
        help="H.264 encoder preset when --transcode-h264 is enabled (e.g., ultrafast/fast/medium/slow).",
    )
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_arg_parser().parse_args()
    convert(
        src=args.src,
        dst=args.dst,
        chunks_size=args.chunks_size,
        force=args.force,
        state_groups_spec=args.state_groups,
        action_groups_spec=args.action_groups,
        transcode_h264=args.transcode_h264,
        h264_crf=args.h264_crf,
        h264_preset=args.h264_preset,
    )


if __name__ == "__main__":
    main()
