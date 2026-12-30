#!/usr/bin/env python3
"""Convert per-task RUABench dual-arm ARX5 LeRobot v2.1 exports into a mixed GR00T N1.7 dataset."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VERSION = "libx264-fast-crf18-yuv420p-bt709-v1"
CAM = [
    ("front", "cam_high"),
    ("left_wrist", "cam_left_wrist"),
    ("right_wrist", "cam_right_wrist"),
]
GROUPS = {
    "left_arm": (0, 6),
    "left_gripper": (6, 7),
    "right_arm": (7, 13),
    "right_gripper": (13, 14),
}
TEMPLATE_INFO = Path(__file__).resolve().parent / "meta-template" / "info.json"


def save_json(path: Path, value, lines: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        if lines:
            for item in value:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        tmp_name = handle.name
    os.replace(tmp_name, path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rel_parquet(episode_id: int) -> str:
    return f"data/chunk-{episode_id // 1000:03d}/episode_{episode_id:06d}.parquet"


def rel_video(episode_id: int, camera: str) -> str:
    return f"videos/chunk-{episode_id // 1000:03d}/observation.images.{camera}/episode_{episode_id:06d}.mp4"


def _decode_rgb(row: dict, column: str) -> np.ndarray:
    from PIL import Image

    arr = np.asarray(Image.open(BytesIO(row[column]["bytes"])).convert("RGB"))
    if arr.shape != (480, 640, 3):
        raise ValueError(f"Expected 480x640x3 RGB frame for {column}, got {arr.shape}")
    return arr


def encode_and_verify_videos(job: dict, output: Path, ffmpeg_bin: str) -> None:
    import av

    t0 = time.monotonic()
    src_path = Path(job["path"])
    idx = job["id"]
    n = job["n"]
    st = src_path.stat()
    if [st.st_size, st.st_mtime_ns] != job["finger"]:
        raise RuntimeError(f"Source file fingerprint changed for episode {idx}: {src_path}")

    receipt = output / "receipts" / job["task"] / f"{idx:06d}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        if (
            saved.get("finger") == job["finger"]
            and saved.get("version") == VERSION
            and all(
                (output / rel_video(idx, cam)).is_file()
                and (output / rel_video(idx, cam)).stat().st_size == saved["cams"][cam]["bytes"]
                for cam, _ in CAM
            )
        ):
            return

    cols = ["frame_index", "timestamp"] + [src_col for _, src_col in CAM]
    ffmpeg_cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "640x480",
        "-framerate",
        "20",
        "-i",
        "pipe:0",
        "-filter_threads",
        "1",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
    ]

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp_dir:
        tmp = Path(tmp_dir)
        pf = pq.ParquetFile(src_path)
        with ExitStack() as stack:
            procs = [
                stack.enter_context(subprocess.Popen(ffmpeg_cmd + [str(tmp / f"{cam}.mp4")], stdin=subprocess.PIPE))
                for cam, _ in CAM
            ]
            try:
                count = 0
                for batch in pf.iter_batches(batch_size=8, columns=cols):
                    for row in batch.to_pylist():
                        if row["frame_index"] != count or abs(row["timestamp"] - count / 20.0) >= 1e-5:
                            raise ValueError(f"Frame/timestamp mismatch at episode {idx} frame {count}")
                        for (_, src_col), proc in zip(CAM, procs, strict=True):
                            assert proc.stdin is not None
                            proc.stdin.write(_decode_rgb(row, src_col).data)
                        count += 1
            finally:
                for proc in procs:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
            if count != n or any(proc.wait() != 0 for proc in procs):
                raise RuntimeError(f"FFmpeg encoding failed for episode {idx} (frames={count}/{n})")

        metrics = {cam: {"sum_mae": 0.0, "worst_mae": 0.0} for cam, _ in CAM}
        with ExitStack() as stack:
            decoders = []
            for cam, _ in CAM:
                container = stack.enter_context(av.open(str(tmp / f"{cam}.mp4")))
                stream = container.streams.video[0]
                stream.thread_type = "NONE"
                stream.codec_context.thread_count = 1
                if (
                    stream.format.name != "yuv420p"
                    or (stream.width, stream.height) != (640, 480)
                    or stream.average_rate != 20
                    or stream.codec_context.colorspace != 1
                ):
                    raise ValueError(f"Unexpected encoded stream properties for episode {idx} cam {cam}")
                decoders.append(iter(container.decode(video=0)))

            count = 0
            for batch in pf.iter_batches(batch_size=8, columns=cols):
                for row in batch.to_pylist():
                    for (cam, src_col), stream_iter in zip(CAM, decoders, strict=True):
                        frame = next(stream_iter)
                        if frame.pts * frame.time_base != Fraction(count, 20):
                            raise ValueError(f"PTS mismatch at episode {idx} cam {cam} frame {count}")
                        delta = np.abs(frame.to_ndarray(format="rgb24").astype("int16") - _decode_rgb(row, src_col))
                        mae = float(delta.mean())
                        if mae > 8.0:
                            raise ValueError(f"Color MAE too high ({mae:.3f}) at episode {idx} cam {cam} frame {count}")
                        metrics[cam]["sum_mae"] += mae
                        metrics[cam]["worst_mae"] = max(metrics[cam]["worst_mae"], mae)
                    count += 1
            if count != n or any(next(stream_iter, None) is not None for stream_iter in decoders):
                raise RuntimeError(f"Decoded frame count mismatch for episode {idx}")

        for cam, _ in CAM:
            dst = output / rel_video(idx, cam)
            dst.parent.mkdir(parents=True, exist_ok=True)
            (tmp / f"{cam}.mp4").replace(dst)
            entry = metrics[cam]
            entry["bytes"] = dst.stat().st_size
            entry["mae"] = entry.pop("sum_mae") / count

        save_json(
            receipt,
            {
                "id": idx,
                "task": job["task"],
                "frames": count,
                "version": VERSION,
                "finger": job["finger"],
                "cams": metrics,
                "seconds": time.monotonic() - t0,
            },
        )


def convert_episode(job: dict, output: Path, ffmpeg_bin: str) -> None:
    n = job["n"]
    columns = ["state", "actions", "timestamp", "index", "task_index", "frame_index", "episode_index"]
    table = pq.read_table(job["path"], columns=columns)
    assert len(table) == n
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n))
    np.testing.assert_array_equal(table["episode_index"].to_numpy(), np.full(n, job["original"]))
    np.testing.assert_array_equal(table["task_index"].to_numpy(), np.full(n, job["oldtid"]))
    np.testing.assert_allclose(table["timestamp"].to_numpy(), np.arange(n) / 20.0, atol=1e-5, rtol=0)
    for name in ("state", "actions"):
        values = np.stack(table[name].to_pylist())
        assert values.shape == (n, 14) and np.isfinite(values).all()

    table = table.rename_columns(["observation.state", "action", *columns[2:]]).replace_schema_metadata(None)
    for key, nums in (
        ("index", np.arange(n) + job["offset"]),
        ("task_index", np.full(n, job["tid"])),
        ("episode_index", np.full(n, job["id"])),
    ):
        table = table.set_column(table.schema.get_field_index(key), key, pa.array(nums, type=pa.int64()))

    path = output / rel_parquet(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(table, tmp)
    assert pq.read_table(tmp).equals(table)
    tmp.replace(path)

    encode_and_verify_videos(job, output, ffmpeg_bin)
    print("verified episode", job["id"], job["task"], n, flush=True)


def prepare_manifest(
    source: Path,
    output: Path,
    *,
    expect_episodes: int | None = None,
    expect_frames: int | None = None,
    expect_tasks: int | None = None,
) -> None:
    info = json.loads(TEMPLATE_INFO.read_text())
    video_template = deepcopy(info["features"]["observation.images.front"])
    for key in list(info["features"]):
        if key.startswith("observation.images."):
            info["features"].pop(key)

    slices = {name: {"start": start, "end": end} for name, (start, end) in GROUPS.items()}
    modality = {
        "state": slices,
        "action": slices,
        "video": {},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }
    for camera, _ in CAM:
        key = f"observation.images.{camera}"
        info["features"][key] = deepcopy(video_template)
        modality["video"][camera] = {"original_key": key}

    jobs: list[dict] = []
    episodes: list[dict] = []
    origins: list[dict] = []
    labels: dict[str, int] = {}
    offset = 0

    task_infos = sorted(source.glob("*/meta/info.json"))
    if not task_infos:
        raise FileNotFoundError(f"No per-task meta/info.json found under {source}")

    for info_path in task_infos:
        task = info_path.parents[1].name
        folder = source / task
        src_info = json.loads(info_path.read_text())
        assert src_info["fps"] == 20 and src_info["robot_type"] == "arx5_dual", (task, src_info["fps"], src_info["robot_type"])
        for src_key, dst_key in (("state", "observation.state"), ("actions", "action")):
            if jobs:
                assert info["features"][dst_key] == src_info["features"][src_key]
            info["features"][dst_key] = src_info["features"][src_key]

        source_labels = {row["task_index"]: row["task"] for row in read_jsonl(folder / "meta/tasks.jsonl")}
        eps = {row["episode_index"]: row for row in read_jsonl(folder / "meta/episodes.jsonl")}
        entries = read_jsonl(folder / "episode_sources.jsonl")
        assert len(entries) == len(eps) == src_info["total_episodes"]

        for origin in entries:
            original = origin["episode_index"]
            label = origin["training_instruction"]
            n = origin["frames"]
            assert n >= 16 and label.strip() and eps[original]["length"] == n
            assert eps[original]["tasks"] == [label] and source_labels[origin["task_index"]] == label
            tid = labels.setdefault(label, len(labels))
            idx = len(jobs)
            data_path = folder / src_info["data_path"].format(
                episode_chunk=original // src_info["chunks_size"],
                episode_index=original,
            )
            st = data_path.stat()
            jobs.append(
                {
                    "id": idx,
                    "n": n,
                    "original": original,
                    "task": task,
                    "offset": offset,
                    "path": str(data_path),
                    "tid": tid,
                    "oldtid": origin["task_index"],
                    "finger": [st.st_size, st.st_mtime_ns],
                }
            )
            offset += n
            episodes.append({"episode_index": idx, "length": n, "tasks": [label]})
            origins.append(dict(origin, source_lerobot_episode=original, episode_index=idx, task_index=tid))

    num_tasks = len({job["task"] for job in jobs})
    if expect_episodes is not None:
        assert len(jobs) == expect_episodes, f"Expected {expect_episodes} episodes, got {len(jobs)}"
    if expect_frames is not None:
        assert offset == expect_frames, f"Expected {expect_frames} frames, got {offset}"
    if expect_tasks is not None:
        assert num_tasks == expect_tasks, f"Expected {expect_tasks} tasks, got {num_tasks}"

    info.update(
        robot_type="arx5_dual",
        total_episodes=len(jobs),
        total_frames=offset,
        total_tasks=len(labels),
        total_videos=len(jobs) * len(CAM),
        total_chunks=(len(jobs) + 999) // 1000,
        splits={"train": f"0:{len(jobs)}"},
    )
    for rel_name, payload in (
        ("meta/info.json", info),
        ("meta/modality.json", modality),
        ("meta/episodes.jsonl", episodes),
        ("meta/tasks.jsonl", [{"task_index": i, "task": t} for t, i in labels.items()]),
        ("episode_sources.jsonl", origins),
    ):
        save_json(output / rel_name, payload, lines=rel_name.endswith(".jsonl"))
    save_json(output / "manifest.jsonl", jobs, lines=True)
    print(f"Froze manifest: tasks={num_tasks} episodes={len(jobs)} frames={offset} labels={len(labels)}", flush=True)


def _worker(args_tuple: tuple[dict, str, str]) -> None:
    job, output_str, ffmpeg_bin = args_tuple
    output = Path(output_str)
    receipt = output / "receipts" / job["task"] / f"{job['id']:06d}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        source_file = Path(job["path"]).stat()
        assert [source_file.st_size, source_file.st_mtime_ns] == job["finger"]
        videos = [output / rel_video(job["id"], name) for name, _ in CAM]
        table = output / rel_parquet(job["id"])
        if (
            saved.get("finger") == job["finger"]
            and saved.get("version") == VERSION
            and table.is_file()
            and all(
                path.is_file() and path.stat().st_size == saved["cams"][name]["bytes"]
                for path, (name, _) in zip(videos, CAM, strict=True)
            )
        ):
            return
        if not all(path.is_file() for path in videos):
            raise RuntimeError(f"Incomplete existing receipt: {receipt}")
    convert_episode(job, output, ffmpeg_bin)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ["RUABENCH_DUAL_SOURCE"]) if "RUABENCH_DUAL_SOURCE" in os.environ else None,
        help="Root directory of per-task ARX5 LeRobot v2.1 source datasets (or set RUABENCH_DUAL_SOURCE)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ["RUABENCH_DUAL_DATASET"]) if "RUABENCH_DUAL_DATASET" in os.environ else None,
        help="Output mixed GR00T dataset directory (or set RUABENCH_DUAL_DATASET)",
    )
    parser.add_argument(
        "--ffmpeg",
        default=os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg",
        help="Path to ffmpeg binary with libx264 support (or set FFMPEG_BIN)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("CONVERSION_WORKERS", "16")),
        help="Number of parallel episode worker processes (default: 16)",
    )
    parser.add_argument("--expect-episodes", type=int, default=None)
    parser.add_argument("--expect-frames", type=int, default=None)
    parser.add_argument("--expect-tasks", type=int, default=None)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="Scan source tasks and freeze manifest.jsonl + meta files")
    mode.add_argument("--task", help="Convert all episodes belonging to a single task ID")
    mode.add_argument("--all", action="store_true", help="Convert all tasks listed in manifest.jsonl")
    args = parser.parse_args()

    if args.output is None:
        parser.error("Provide --output or set RUABENCH_DUAL_DATASET")

    output = args.output.expanduser().resolve()

    if args.freeze:
        if args.source is None:
            parser.error("Provide --source or set RUABENCH_DUAL_SOURCE when using --freeze")
        manifest = output / "manifest.jsonl"
        if manifest.exists():
            raise SystemExit(f"Manifest already frozen: {manifest}")
        prepare_manifest(
            args.source.expanduser().resolve(),
            output,
            expect_episodes=args.expect_episodes,
            expect_frames=args.expect_frames,
            expect_tasks=args.expect_tasks,
        )
        return

    all_jobs = read_jsonl(output / "manifest.jsonl")
    tasks = sorted({job["task"] for job in all_jobs}) if args.all else [args.task]
    for task in tasks:
        entries = [job for job in all_jobs if job["task"] == task]
        if not entries:
            raise SystemExit(f"No manifest entries found for task {task!r}")
        work_items = [(job, str(output), args.ffmpeg) for job in entries]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(_worker, work_items))
        save_json(output / "completed" / f"{task}.json", {"task": task, "episodes": len(entries)})
        print(f"Completed task {task} ({len(entries)} episodes)", flush=True)


if __name__ == "__main__":
    main()
