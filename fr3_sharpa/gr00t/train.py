"""Convert Wave01 joints to LeRobot and fine-tune the native GR00T N1.7 model."""

import json
import tempfile
from pathlib import Path

from fr3_sharpa import data
from fr3_sharpa import sdk as backend
from infra.artifacts import write_json
from infra.dataset import selected_episodes
from infra.lerobot import verify_cache, verify_videos, video_feature, write_cache_checksums

CAMERAS = {"external": "agentview", "right_wrist": "wrist"}


def prepare(job):
    with data.staging(job, cache_joints=True) as stage:
        env = {
            "cwd": job.dex,
            "WS": stage,
            "RUA_JOINT_CACHE": stage / "cache",
            "RUA_LEROBOT_OUT": stage / "lerobot",
            "RUA_TASK": "all-eight",
        }
        backend.python("gr00t_book/prepare.py", **env)
        first, _ = next(selected_episodes(job.episodes))
        if "videos" in first:
            # Match the template to the linked cameras, including RGB lossless recordings.
            if "parquet" in first:
                source = json.loads((job.raw / "meta/info.json").read_text())["features"]
            else:
                source = {
                    f"observation.images.{cam}": video_feature(first["format"]) for cam in CAMERAS.values()
                }
            path = stage / "lerobot/meta/info.json"
            info = json.loads(path.read_text())
            for target, camera in CAMERAS.items():
                info["features"][f"observation.images.{target}"] = source[f"observation.images.{camera}"]
            write_json(path, info)
            write_cache_checksums(stage / "lerobot")
        backend.python(
            "-m",
            "gr00t.data.stats",
            "--dataset-path",
            stage / "lerobot",
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            job.dex / "gr00t_book/wave01_config.py",
            **env,
        )
        backend.python("gr00t_book/check_adapter.py", **env)


def verify_links(job):
    root = job.work / "data/lerobot"
    verify_cache(root)
    info = json.loads((root / "meta/info.json").read_text())
    for i, (row, _) in enumerate(selected_episodes(job.episodes)):
        videos = {f"observation.images.{key}": job.raw / row["videos"][cam] for key, cam in CAMERAS.items()}
        verify_videos(root, info, i, videos)


def train(job):
    plan = backend.training_plan(job)
    if job.raw is not None:
        verify_links(job)
    cfg = job.cfg["train"]
    base = backend.required("RUA_WAVE_GR00T_BASE")
    target = job.work / "training"
    with tempfile.TemporaryDirectory(dir=job.work) as temp:
        root = Path(temp)
        backend.link_cosmos(base, root)
        backend.python(
            *plan.launch,
            job.dex / "gr00t_book/stop_after.py",
            "--stop-after",
            plan.stop,
            "--save-from",
            plan.save_from,
            *cfg["train_options"],
            "--base-model-path",
            base,
            "--dataset-path",
            job.work / "data/lerobot",
            "--embodiment-tag",
            "NEW_EMBODIMENT",
            "--modality-config-path",
            job.dex / "gr00t_book/wave01_config.py",
            "--num-gpus",
            plan.world,
            "--global-batch-size",
            plan.profile["global_batch"],
            "--max-steps",
            cfg["training_steps"],
            "--learning-rate",
            cfg["learning_rate"],
            "--dataloader-num-workers",
            plan.profile["num_workers"],
            "--save-steps",
            plan.save_every,
            "--output-dir",
            target,
            cwd=root,
        )
    if plan.rank == 0:
        checkpoint = target / f"checkpoint-{plan.stop}"
        completed = int((checkpoint / "EVAL_READY").read_text())
        backend.record_training(job, checkpoint, plan.stop, completed)


if __name__ == "__main__":
    from infra.__main__ import main

    main(target=__spec__.name)
