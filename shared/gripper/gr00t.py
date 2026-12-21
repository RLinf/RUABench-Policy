"""GR00T N1.7 gripper conversion, native training and standalone inference."""

import importlib.util
import json
import os
import runpy
import shlex
import subprocess
import sys
import tempfile
import time
from contextlib import chdir, nullcontext
from pathlib import Path

from infra import artifacts, sources
from infra.lerobot import verify_cache, verify_videos, write_cache_checksums
from shared.gr00t import gr00t_files
from shared.gripper import data as gripper_data

EMBODIMENT_TAG = "new_embodiment"
LANGUAGE_KEY = "annotation.human.task_description"


def launch(ctx):
    repo = ctx.repo("gr00t")
    ctx.launch("gr00t", paths=[repo, sources.ROOT], lerobot=ctx.lerobot, repo=repo, tasks=ctx.tasks)


def scale_smoke(profile, count, env):
    profile.update(NNODES=1, GPUS_PER_NODE=count, GLOBAL_BATCH_SIZE=count)


def training_dir(repo):
    (entry,) = repo.glob("*_training/train-100k.sh")
    return entry.parent


def _video_key(name):
    return "front" if name == "main_rgb" else name.removesuffix("_rgb")


def _converter(source, cfg):
    # The pinned encoder accepts arbitrary camera pairs. Give each invocation
    # a private module instance so its two or three views cannot leak to others.
    spec = importlib.util.spec_from_file_location("gr00t_video", source / "arx5_dual/convert.py")
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    encoder.CAM = [(_video_key(key), col) for key, col in cfg["cameras"].items()]
    return encoder


def mix(job, rows, output):
    """Merge selected task exports, assigning global episode, label and frame IDs."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = training_dir(job.repo)
    template = source / job.cfg["template"]
    info = json.loads((template / "info.json").read_text())
    modality = json.loads((template / "modality.json").read_text())
    encoder = _converter(source, job.cfg)
    if list(modality["video"]) != [key for key, _ in encoder.CAM]:
        raise ValueError("GR00T cameras do not match the selected modality template")
    linked = "videos" in rows[0][0]
    if linked:
        meta = job.lerobot / rows[0][0]["task_id"] / "meta/info.json"
        features = json.loads(meta.read_text())["features"]
    for camera, column in encoder.CAM:
        key = modality["video"][camera]["original_key"]
        if linked:
            info["features"][key] = features[column]
        else:
            info["features"][key]["info"]["video.pix_fmt"] = "yuv420p"
    labels, origins, episodes = {}, [], []
    columns = ["state", "actions", "timestamp", "index", "task_index", "frame_index", "episode_index"]
    offset = 0
    for i, (origin, file) in enumerate(rows):
        n, text = origin["frames"], origin["training_instruction"]
        if n < job.cfg["horizon"]:
            raise ValueError(f"{file} is shorter than the GR00T action horizon")
        task_id = labels.setdefault(text, len(labels))
        table = pq.read_table(file, columns=columns)
        for key in ("state", "actions"):
            x = np.stack(table[key].to_numpy())
            if x.shape != (n, job.cfg["action_dim"]) or not np.isfinite(x).all():
                raise ValueError(f"Invalid GR00T {key} in {file}")
        np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(n))
        for key in ("episode_index", "task_index"):
            np.testing.assert_array_equal(table[key].to_numpy(), np.full(n, origin[key]))
        table = table.rename_columns(["observation.state", "action", *columns[2:]]).replace_schema_metadata(
            None
        )
        for key, values in (
            ("index", np.arange(n) + offset),
            ("episode_index", np.full(n, i)),
            ("task_index", np.full(n, task_id)),
        ):
            table = table.set_column(
                table.schema.get_field_index(key), key, pa.array(values, type=pa.int64())
            )
        dest = output / encoder.rel_parquet(i)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest)
        stat = file.stat()
        entry = {
            "id": i,
            "task": origin["task_id"],
            "path": str(file),
            "n": n,
            "finger": [stat.st_size, stat.st_mtime_ns],
        }
        if linked:
            task = job.lerobot / origin["task_id"]
            for camera, column in encoder.CAM:
                path = output / encoder.rel_video(i, camera)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.symlink_to((task / origin["videos"][column]).resolve(strict=True))
        else:
            encoder.encode_and_verify_videos(entry, output, os.environ.get("FFMPEG_BIN", "ffmpeg"))
        episodes.append({"episode_index": i, "length": n, "tasks": [text]})
        origins.append(
            dict(origin, source_lerobot_episode=origin["episode_index"], episode_index=i, task_index=task_id)
        )
        offset += n
        print(f"Verified GR00T episode {i + 1}/{len(rows)}: {origin['task_id']}, {n} frames", flush=True)

    count = len(episodes)
    info.update(
        total_frames=offset,
        total_tasks=len(labels),
        total_episodes=count,
        total_videos=count * len(encoder.CAM),
        total_chunks=(count + 999) // 1000,
        splits={"train": f"0:{count}"},
    )
    encoder.save_json(output / "meta/info.json", info)
    encoder.save_json(output / "meta/modality.json", modality)
    encoder.save_json(
        output / "meta/tasks.jsonl", [{"task": t, "task_index": j} for t, j in labels.items()], lines=True
    )
    encoder.save_json(output / "meta/episodes.jsonl", episodes, lines=True)
    encoder.save_json(output / "episode_sources.jsonl", origins, lines=True)
    if linked:
        write_cache_checksums(output)


def verify_loader(job, dataset, rows):
    import numpy as np
    from gr00t.data import stats
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
    from gr00t.data.state_action.state_action_processor import StateActionProcessor

    registered = runpy.run_path(str(training_dir(job.repo) / job.cfg["modality"]))
    config, tag = registered["config"], registered["TAG"]
    stats.generate_stats(dataset)
    stats.generate_rel_stats(dataset, tag)
    loader = LeRobotEpisodeLoader(dataset, config)
    if len(loader) != len(rows):
        raise ValueError("GR00T loader returned an incomplete dataset")
    processor = StateActionProcessor(
        {tag.value: config},
        {tag.value: loader.get_dataset_statistics()},
        use_relative_action=True,
        use_percentiles=False,
    )
    checked = set()
    for i, (origin, _) in enumerate(rows):
        pair = origin["task_id"], origin["scene"]
        if pair in checked:
            continue
        frame = origin["frames"] - job.cfg["horizon"]
        episode = loader.load_episode(i, lambda _, index=frame: np.array([index]))
        step = extract_step_data(episode, frame, config, tag)
        if step.text != origin["training_instruction"] or any(
            np.asarray(step.images[k][0]).shape != (480, 640, 3) for k in config["video"].modality_keys
        ):
            raise ValueError(f"Incorrect GR00T images or language at episode {i}")
        normalized = processor.apply_action(step.actions, tag.value, step.states)
        absolute = processor.unapply_action(normalized, tag.value, step.states)
        for key, target in step.actions.items():
            np.testing.assert_allclose(absolute[key], target, atol=1e-5, rtol=0)
        checked.add(pair)


def verify_mixed(job, dataset, rows):
    artifacts.prepared(dataset, gripper_data.manifest(job, rows))
    if "videos" not in rows[0][0]:
        return
    verify_cache(dataset)
    info = json.loads((dataset / "meta/info.json").read_text())
    for i, (origin, _) in enumerate(rows):
        task = job.lerobot / origin["task_id"]
        videos = {
            f"observation.images.{_video_key(name)}": task / origin["videos"][column]
            for name, column in job.cfg["cameras"].items()
        }
        verify_videos(dataset, info, i, videos)


def prepare(job):
    dataset = job.work / "mixed"
    rows = list(gripper_data.episodes(job))
    if dataset.exists():
        verify_mixed(job, dataset, rows)
        return verify_loader(job, dataset, rows)
    selected = gripper_data.manifest(job, rows)
    with tempfile.TemporaryDirectory(dir=job.work) as temporary:
        output = Path(temporary) / "mixed"
        mix(job, rows, output)
        verify_loader(job, output, rows)
        artifacts.write_json(output / "prepared.json", selected)
        output.rename(dataset)


def training_model(source, work):
    """The pinned processor ignores --no-use-percentiles when restoring its config."""
    source = Path(source).expanduser().resolve(strict=True)
    files = gr00t_files(source)
    config = json.loads((source / "processor_config.json").read_text())
    if config["processor_kwargs"].get("use_percentiles") is False:
        return source
    model = work / "base"
    model.mkdir()
    for file in files:
        if file.name != "processor_config.json":
            (model / file.name).symlink_to(file)
    config["processor_kwargs"]["use_percentiles"] = False
    artifacts.write_json(model / "processor_config.json", config)
    print(f"Using min/max normalization with unmodified weights from {source}", flush=True)
    return model


def train(job):
    dataset = job.work / "mixed"
    verify_mixed(job, dataset, list(gripper_data.episodes(job)))
    profile = job.cfg["smoke" if job.smoke else "train"]
    output = job.work / "checkpoints"
    nodes = profile["NNODES"]
    rank = int(os.getenv("NODE_RANK", "0" if nodes == 1 else "-1"))
    if not 0 <= rank < nodes:
        raise ValueError(f"Set NODE_RANK to a rank between 0 and {nodes - 1}")
    if output.exists() and rank == 0:
        raise FileExistsError(f"Use a fresh GR00T run directory: {output}")
    env = dict(os.environ, **{k: str(v) for k, v in profile.items()})
    if not env.get("GR00T_MODEL"):
        raise ValueError("Set GR00T_MODEL to the local GR00T N1.7 base model directory")
    env.update(
        PYTHON_BIN=sys.executable,
        DATASET_PATH=str(dataset),
        OUTPUT_DIR=str(output),
        GR00T_OUTPUT=str(output),
        RESUME_FROM_CHECKPOINT="0",
        WANDB_MODE="disabled",
    )
    source = training_dir(job.repo)
    script = source / job.cfg["trainer"]
    # The Panda script requires the training package's dataset variable.
    prefix = source.name.removesuffix("_training").upper()
    env[f"{prefix}_DATASET"] = str(dataset)
    command = ["bash", str(script)]
    cosmos = env.get("GR00T_COSMOS_ROOT")
    with tempfile.TemporaryDirectory(dir=job.work) as temporary:
        model = training_model(env["GR00T_MODEL"], Path(temporary))
        env.update(GR00T_MODEL=str(model), BASE_MODEL_PATH=str(model))
        if cosmos:
            # The scripts change directories. Run their exact command here so
            # nvidia/Cosmos-Reason2-2B resolves without writing to the checkout.
            backbone = Path(cosmos).expanduser().resolve() / "nvidia/Cosmos-Reason2-2B"
            if not (backbone / "config.json").is_file():
                raise FileNotFoundError(f"Missing local Cosmos backbone in {backbone}")
            command = shlex.split(subprocess.check_output([*command, "--print-command"], env=env, text=True))
            env.update(TOKENIZERS_PARALLELISM="false", NO_ALBUMENTATIONS_UPDATE="1")
            (Path(temporary) / "nvidia").symlink_to(backbone.parent, target_is_directory=True)
        subprocess.run(command, env=env, cwd=temporary, check=True)
    if rank == 0:
        steps = profile["MAX_STEPS"]
        path = output / f"checkpoint-{steps}"
        if json.loads((path / "trainer_state.json").read_text())["global_step"] != steps:
            raise ValueError(f"GR00T did not complete {steps} optimizer steps")
        artifacts.trained(job, path, steps)


def infer(job, groups):
    path, _ = checkpoint_files(job)

    import numpy as np
    import torch
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    cosmos = os.environ.get("GR00T_COSMOS_ROOT")
    if cosmos and not (Path(cosmos).expanduser() / "nvidia/Cosmos-Reason2-2B/config.json").is_file():
        raise FileNotFoundError("GR00T_COSMOS_ROOT must contain nvidia/Cosmos-Reason2-2B/config.json")
    seed = job.cfg["inference"]["default_seed"]
    torch.manual_seed(seed)
    with chdir(Path(cosmos).expanduser()) if cosmos else nullcontext():
        policy = Gr00tPolicy(EMBODIMENT_TAG, str(path), device="cuda:0", strict=True)
    if not policy.processor.use_relative_action or policy.processor.use_percentiles:
        raise ValueError("GR00T checkpoint must enable relative action decoding with min/max normalization")

    obs = gripper_data.observation(job)
    # Loading the model may consume random numbers before action sampling.
    torch.manual_seed(seed)
    videos = {_video_key(key): obs[key][None, None] for key in job.cfg["cameras"]}
    state = obs["state"]
    state_fields = {}
    offset = 0
    for name, size in groups:
        state_fields[name] = state[None, None, offset : offset + size]
        offset += size
    inputs = {
        "video": videos,
        "state": state_fields,
        "language": {LANGUAGE_KEY: [[obs["prompt"]]]},
    }
    start = time.perf_counter()
    decoded, _ = policy.get_action(inputs)
    # GR00T has already converted the relative arm targets to absolute joint angles.
    parts = []
    for name, size in groups:
        values = np.asarray(decoded[name])
        if values.shape != (1, job.cfg["horizon"], size):
            raise ValueError(f"Unexpected GR00T {name} action shape {values.shape}")
        parts.append(values[0])
    actions = np.concatenate(parts, axis=-1)
    artifacts.write_prediction(
        job,
        path,
        episode=obs["episode_id"],
        prompt=obs["prompt"],
        actions=actions,
        model_inference_s=time.perf_counter() - start,
    )


def checkpoint_files(job):
    path = artifacts.checkpoint(job)
    files = gr00t_files(path)
    verify = runpy.run_path(str(training_dir(job.repo) / "verify_checkpoint.py"))["verify_checkpoint"]
    report = verify(path, embodiment=job.cfg["robot"])
    if not report["ok"]:
        raise ValueError(f"Invalid GR00T checkpoint: {report['errors']}")
    return path, files


def export(job):
    path, files = checkpoint_files(job)
    artifacts.export(job, path, files)
