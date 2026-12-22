"""Prepare task-local LeRobot v2.1 inputs for the pinned FastWAM trainer."""

import hashlib
import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

from infra import artifacts
from shared.gripper import data as gripper_data


def namespace(repo):
    """Read the shared task, utility and environment prefix from the installed adapter."""
    (prepare,) = (repo / "scripts").glob("prepare_*.py")
    return prepare.stem.removeprefix("prepare_")


def compose_config(job, backbone):
    """Resolve the same task, data and model settings for SFT, export and inference."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(job.repo / "configs"), version_base="1.3"):
        task = f"{namespace(job.repo)}_{job.cfg['task_config']}"
        cfg = compose(config_name="train", overrides=["task=" + task])
    cfg.model.action_dit_pretrained_path = str(backbone)
    for split in (cfg.data.train, cfg.data.val):
        split.dataset_dirs = [str(job.lerobot / task) for task in job.tasks]
        split.pretrained_norm_stats = str(job.work / "dataset_stats.json")
        split.text_embedding_cache_dir = str(job.work / "text_cache")
        # A one-episode task has no training rows with the upstream 5% holdout.
        split.val_set_proportion = job.cfg["smoke" if job.smoke else "train"]["val_set_proportion"]
    OmegaConf.resolve(cfg)
    train = cfg.data.train
    if (
        cfg.model.proprio_dim != job.cfg["action_dim"]
        or cfg.model.action_dit_config.action_dim != job.cfg["action_dim"]
        or cfg.model.action_scheduler.infer_shift != job.cfg["inference"]["action_shift"]
        or cfg.model.action_scheduler.train_shift != job.cfg["action_shift"]
        or train.context_len != job.cfg["context_length"]
        or train.num_frames != job.cfg["horizon"] + 1
        or [view.source_key for view in train.shape_meta.images] != list(job.cfg["cameras"].values())
    ):
        raise ValueError("FastWAM data or model configuration differs from recipe.json")
    return cfg


def training_rows(rows, dataset, validation, train):
    """Match the upstream split by task and task-local episode ID."""
    splits = []
    ids = set()
    for training, holdout in zip(
        dataset.multi_dataset._datasets, validation.multi_dataset._datasets, strict=True
    ):
        train_ids, val_ids = set(training.episodes), set(holdout.episodes)
        if (
            training.root != holdout.root
            or train_ids & val_ids
            or train_ids | val_ids != set(training.meta.episodes)
        ):
            raise ValueError(f"Invalid FastWAM episode split for {training.root}")
        ids.update((training.root.name, i) for i in train_ids)
        splits.append(
            {
                "task": training.root.name,
                "dataset_dir": str(training.root),
                "train": training.episodes,
                "val": holdout.episodes,
            }
        )
    artifacts.write_json(
        Path(train.pretrained_norm_stats).parent / "episode_split.json",
        {
            "tasks": splits,
            "val_set_proportion": train.val_set_proportion,
            "action_window": train.num_frames - 1,
        },
    )
    return [(r, p) for r, p in rows if (r["task_id"], r["episode_index"]) in ids]


def numeric_statistics(cfg, rows, adapter, *, smoke):
    """Compute statistics on the native training split without loading RGB columns."""
    import torch
    from fastwam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json
    from hydra.utils import instantiate

    train = cfg.data.train
    dataset = adapter.open_numeric_split(train)
    if not smoke:
        validation = adapter.open_numeric_split(cfg.data.val)
        rows = training_rows(rows, dataset, validation, train)
    processor = instantiate(train.processor)
    stats = dataset.get_dataset_stats(processor)
    if stats["num_episodes"] != len(rows) or stats["num_transition"] != sum(r["frames"] for r, _ in rows):
        raise ValueError("FastWAM statistics do not cover the selected episodes")
    for key in ("state", "action"):
        for value in stats[key]["default"].values():
            if value.shape[-1] != cfg.model.proprio_dim or not torch.isfinite(value).all():
                raise ValueError(f"Invalid FastWAM {key} statistics")
        if not smoke and not (stats[key]["default"]["global_std"] > 0).all():
            raise ValueError(f"Degenerate {key} standard deviation")
    processor.set_normalizer_from_stats(stats)
    save_dataset_stats_to_json(stats, train.pretrained_norm_stats)


def extra_instructions():
    """Load optional extra prompts for text-embedding precomputation."""
    if filename := os.environ.get("FASTWAM_PROMPTS"):
        return sorted({line.strip() for line in Path(filename).read_text().splitlines() if line.strip()})
    return []


def encode_text(cfg, cache, datasets, instruction=None):
    """Run the pinned encoder for a training selection or one recorded instruction."""
    import precompute_text_embeds as encoder
    from omegaconf import OmegaConf

    data = {
        "dataset_dirs": datasets,
        "text_embedding_cache_dir": str(cache),
        "context_len": cfg.data.train.context_len,
    }
    settings = {"model": cfg.model, "data": data, "overwrite": False, "override_instruction": instruction}
    encoder.main(OmegaConf.create(settings))


def inference_cache(job, checkpoint, instruction):
    """Keep published bundles read-only when a recorded prompt is missing."""
    from fastwam.eval.server import DEFAULT_PROMPT, resolve_model_files

    _, _, _, published, _, cfg = resolve_model_files(checkpoint)
    prompt = DEFAULT_PROMPT.format(task=instruction)
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    filename = f"{digest}.t5_len{cfg.data.train.context_len}.wan22ti2v5b.pt"
    if (published / filename).is_file():
        return published
    cache = job.work / "text_cache"
    if not (cache / filename).is_file():
        model = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"]) / cfg.model.model_id
        if (
            not (model / "models_t5_umt5-xxl-enc-bf16.pth").is_file()
            or not (model / "google/umt5-xxl").is_dir()
        ):
            raise FileNotFoundError(
                f"Uncached instruction. Download models_t5_umt5-xxl-enc-bf16.pth and google/umt5-xxl/ to {model}"
            )
        encode_text(cfg, cache, [], instruction)
    return cache


def prepare_text(job, cfg):
    """Encode training and optional custom prompts together with one T5 model load."""
    import precompute_text_embeds as encoder
    import torch
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset

    train = cfg.data.train
    datasets = list(train.dataset_dirs)
    extra = extra_instructions()
    if extra:
        folder = job.work / "eval_prompts"
        (folder / "meta").mkdir(parents=True, exist_ok=True)
        (folder / "meta/tasks.jsonl").write_text("".join(json.dumps({"task": text}) + "\n" for text in extra))
        datasets.append(str(folder))
    cache = train.text_embedding_cache_dir
    length = train.context_len
    encode_text(cfg, cache, datasets)
    lookup = SimpleNamespace(text_embedding_cache_dir=cache, context_len=length)
    prompts = encoder._read_unique_prompts(datasets)
    for prompt in prompts:
        context, mask = RobotVideoDataset._get_cached_text_context(lookup, prompt)
        if (
            context.shape != (length, cfg.model.video_dit_config.text_dim)
            or context.dtype != torch.bfloat16
            or not torch.isfinite(context).all()
            or not 0 < int(mask.sum()) < length
        ):
            raise ValueError(f"Invalid or truncated FastWAM embedding for {prompt!r}")
    return len(prompts)


def prepare(job):
    from omegaconf import OmegaConf

    adapter = import_module(f"prepare_{namespace(job.repo)}")

    rows = list(gripper_data.episodes(job))
    linked = "videos" in rows[0][0]
    expected = "video" if linked else "image"
    for task in job.tasks:
        info = json.loads((job.lerobot / task / "meta/info.json").read_text())
        if not job.smoke and info["total_episodes"] < 2:
            raise ValueError(
                f"{task} needs two episodes for the training/validation split. Use --smoke for one."
            )
        for column in job.cfg["cameras"].values():
            feature = info["features"][column]
            if feature["dtype"] != expected or feature["shape"] != [480, 640, 3]:
                raise ValueError(f"Expected a 480x640 RGB image in {task}/{column}")

    backbone = Path(os.environ.get("FASTWAM_ACTION_DIT", job.work / "action_dit.pt")).resolve()
    cfg = compose_config(job, backbone)
    OmegaConf.save(cfg, job.work / "resolved-config.yaml")
    if job.smoke or linked:
        numeric_statistics(cfg, rows, adapter, smoke=job.smoke)
    else:
        adapter.prepare_stats(cfg)
    if not os.environ.get("FASTWAM_ACTION_DIT"):
        # Supply the resolved model, avoiding the upstream 7-D interpolation fallback.
        model_config = job.work / "backbone.yaml"
        OmegaConf.save(cfg.model, model_config)
        subprocess.run(
            [
                sys.executable,
                str(job.repo / "scripts/preprocess_action_dit_backbone.py"),
                "--model-config",
                str(model_config),
                "--output",
                str(backbone),
                "--device",
                os.getenv("FASTWAM_PREPROCESS_DEVICE", "cuda:0"),
                "--dtype",
                "bfloat16",
            ],
            check=True,
        )
    if not backbone.is_file():
        raise FileNotFoundError(backbone)
    prompts = prepare_text(job, cfg)
    artifacts.write_json(
        job.work / "prepared.json",
        {
            **artifacts.identity(job),
            **gripper_data.manifest(job, rows),
            "backbone": str(backbone),
            "prompt_count": prompts,
        },
    )
