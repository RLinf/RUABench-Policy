"""Load and identify frozen layout trials and their paired assets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from ruabench.runner.evaluation.policy_spec import PolicySpec

HERE = Path(__file__).resolve().parents[4]
LAYOUT_REPO = os.environ.get("RUABENCH_LAYOUT_REPO", "RLinf/RUABench")
DEFAULT_LAYOUT_REVISION = "ebd4a161cdab01e43dc96457558713f64917eeee"
ASSET_REPO = os.environ.get("RUABENCH_ASSET_REPO", "RLinf/RUABench")
DUAL_ARX5 = "dual_arx5_gripper"
LAYOUT_TABLE_SCHEMA = "ruabench.layout-table.v1"
ALL_SCENES = ("home", "laboratory", "warehouse")

LAYOUT_RUNTIME_DEFAULTS = {
    "physics_profile": "frozen",
    "parallel_physics_threads": None,
    "render_phase_s": None,
}

# Repo-level release tags should not invalidate byte-identical per-trial layouts.
NON_INVALIDATING_IDENTITY_KEYS = frozenset(
    {"layout_revision", "manifest_sha256", "release", "completed_utc"}
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def revision(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise ValueError(f"expected a 40-char hex git revision, got {value!r}")
    return value


def git_output(repo: Path, *args: str) -> str:
    return (
        subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL)
        .decode("utf-8")
        .strip()
    )


def git_head_commit(repo: Path) -> str | None:
    try:
        return git_output(repo, "rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return None


def trial_id(row: dict[str, Any]) -> str:
    return f"{row['task']}/{row['scene']}/{row['seed']}"


def member(root: Path, rel: str | Path) -> Path:
    root = root.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"path escapes root {root}: {rel}")
    return path


def select_trials(
    table: dict[str, Any],
    *,
    embodiment: str = "panda_gripper",
    tasks: list[str] | tuple[str, ...] = (),
    scenes: list[str] | tuple[str, ...] = (),
    layout_indices: list[int] | tuple[int, ...] = (),
    shard: int = 0,
    shards: int = 1,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select and deterministically shard trials from an ruabench.layout-table.v1 manifest."""
    if table.get("schema") != LAYOUT_TABLE_SCHEMA or table.get("embodiment") != embodiment:
        raise ValueError(f"expected a {embodiment} ruabench.layout-table.v1 manifest")
    if not 0 <= shard < shards:
        raise ValueError("require 0 <= shard < shards")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    task_filter = list(dict.fromkeys(tasks))
    task_set = set(task_filter)
    scene_set = set(scenes)
    index_set = set(layout_indices)

    seen_ids: set[str] = set()
    matched: list[dict[str, Any]] = []
    present_tasks: set[str] = set()
    for row in table["trials"]:
        task = row["task"]
        if task_set and task not in task_set:
            continue
        if scene_set and row["scene"] not in scene_set:
            continue
        if index_set and row.get("layout_index") not in index_set:
            continue
        tid = trial_id(row)
        if tid in seen_ids:
            raise ValueError(f"duplicate trial in manifest: {tid}")
        seen_ids.add(tid)
        present_tasks.add(task)
        matched.append(row)

    matched.sort(key=lambda r: (r["task"], r["scene"], r.get("layout_index", -1), r["seed"]))
    sharded = [row for idx, row in enumerate(matched) if idx % shards == shard]
    if limit is not None:
        sharded = sharded[:limit]
    missing_tasks = [t for t in task_filter if t not in present_tasks]
    return sharded, missing_tasks


def check_layout(
    layout_path: Path, row: dict[str, Any], *, contract_metadata: dict | None = None
) -> None:
    data = layout_path.read_bytes()
    obj = json.loads(data)
    if (
        sha256_bytes(data) != row["sha256"]
        or obj["task_id"] != row["task"]
        or obj["layout_id"] != row["layout_id"]
        or obj["source_seed"] != row["seed"]
        or obj["resolved"]["environment"]["scene"]["kind"] != row["scene"]
    ):
        raise ValueError(f"layout identity mismatch: {row['path']}")
    if contract_metadata is not None:
        environment = obj["resolved"]["environment"]
        camera = environment["camera"]
        if not (
            camera["enabled"]
            and camera["wrist"]["enabled"]
            and camera["frequency_hz"] == 20
            and environment["simulation"]["physics_hz"] == 200
        ):
            raise ValueError(
                f"dual-arm evaluation requires 200 Hz physics and 20 Hz cameras: {layout_path}"
            )
        from omegaconf import OmegaConf

        from ruabench.env.robot.config import arm_configs

        actual = arm_configs(OmegaConf.create(environment["robot"]))
        expected = {arm["arm_id"]: arm for arm in contract_metadata["contract"]["arms"]}
        if set(actual) != set(expected):
            raise ValueError(f"frozen robot arms differ from the policy contract: {layout_path}")
        for name, arm in actual.items():
            model = arm.get("model_config")
            if not hasattr(model, "get"):
                if arm.get("robot_name") not in {"arx5", "arx5_compact", "x5"}:
                    raise ValueError(f"frozen robot is not an ARX5 gripper: {layout_path}/{name}")
                continue
            if (
                list(model.get("arm_joint_names", ())) != expected[name]["joint_names"]
                or not (model.get("gripper_max_width_m") or 0) > 0
            ):
                raise ValueError(
                    f"frozen robot joints differ from the policy contract: {layout_path}/{name}"
                )


def build_identity(
    row: dict[str, Any],
    *,
    spec: PolicySpec,
    factory: str | None,
    tier: dict[str, Any],
    method: str,
    checkpoint: str,
    controller_commit: str | None,
    layout_revision: str | None,
    asset_revision: str,
    manifest_sha256: str,
    release: str | None = None,
    contract_metadata: dict | None = None,
    extra_args: list[str] | tuple[str, ...] = (),
    controller_bin: str | None = None,
) -> dict[str, Any]:
    return {
        "row": row,
        **LAYOUT_RUNTIME_DEFAULTS,
        "layout_sha256": row["sha256"],
        "layout_id": row["layout_id"],
        "seed": row["seed"],
        "policy": spec.name,
        "factory": factory,
        "control_hz": spec.control_hz,
        "chunk_size": (
            contract_metadata["contract"]["execute_steps"]
            if contract_metadata is not None
            else spec.chunk_size
        ),
        **(
            {"pi05_contract": contract_metadata["contract"]}
            if contract_metadata is not None
            else {}
        ),
        "difficulty": tier["difficulty"],
        "mode": tier["mode"],
        "time_scale": tier["time_scale"],
        "method": method,
        "method_kind": spec.kind,
        "checkpoint": checkpoint,
        "extra_args": list(extra_args),
        "controller_bin": controller_bin,
        "controller_commit": controller_commit,
        "asset_revision": asset_revision,
        "layout_revision": layout_revision,
        "manifest_sha256": manifest_sha256,
        "release": release,
    }


def identity_matches(recorded: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(recorded, dict):
        return False
    for key, value in expected.items():
        if key in NON_INVALIDATING_IDENTITY_KEYS:
            continue
        if key == "pi05_contract" and key not in recorded:
            previous = recorded.get("policy_contract", {})
            actual = previous.get("contract")
        elif key == "extra_args":
            actual = recorded.get(key, [])
        elif key == "controller_bin":
            actual = recorded.get(key, None)
        else:
            actual = recorded.get(key, LAYOUT_RUNTIME_DEFAULTS.get(key))
        if actual != value:
            return False
    return True


def load_layout_source(
    *,
    local_layouts: Path | None,
    embodiment: str,
    layout_revision: str | None,
    cache: Path | None,
) -> tuple[dict[str, Any], Path, dict[str, Any], Any]:
    prefix = f"embodiments/{embodiment}"
    if local_layouts is not None:
        base = local_layouts.resolve()
        version_doc = read_json(base / "version.json")
        manifest_path = member(base, f"{prefix}/manifest.json")
        table = read_json(manifest_path)

        def fetch_local(rel_path: str) -> Path:
            path = member(base, rel_path)
            if not path.is_file():
                raise FileNotFoundError(f"missing layout file in local snapshot: {path}")
            return path

        return version_doc, manifest_path, table, fetch_local

    if cache is None:
        raise ValueError("either --local-layouts or --cache is required")
    from huggingface_hub import hf_hub_download

    cache_dir = cache.resolve()

    def fetch_hf(rel_path: str) -> Path:
        return Path(
            hf_hub_download(
                LAYOUT_REPO,
                rel_path,
                repo_type="dataset",
                revision=layout_revision,
                cache_dir=cache_dir,
            )
        )

    version_doc = read_json(fetch_hf("version.json"))
    manifest_path = fetch_hf(f"{prefix}/manifest.json")
    table = read_json(manifest_path)
    return version_doc, manifest_path, table, fetch_hf


def resolve_assets(
    *,
    asset_root: Path | None,
    asset_revision: str,
    cache: Path | None,
) -> Path:
    if asset_root is not None:
        resolved = asset_root.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"--asset-root does not exist: {resolved}")
        return resolved
    if cache is None:
        raise ValueError("either --asset-root or --cache is required to locate RUABench assets")
    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            ASSET_REPO,
            repo_type="dataset",
            revision=asset_revision,
            local_dir=cache.resolve() / "ruabench-assets" / asset_revision,
            allow_patterns=["assets/**"],
        )
    )
    return downloaded / "assets"


def detect_layout_embodiment(layout_path: Path) -> str:
    """Read the frozen robot composition without resolving any assets."""
    robot = read_json(layout_path)["resolved"]["environment"]["robot"]
    arms = robot.get("robots") or [robot]
    if isinstance(arms, dict):
        arms = list(arms.values())
    if not isinstance(arms, list) or not all(isinstance(arm, dict) for arm in arms):
        raise ValueError(f"invalid frozen robot inventory: {layout_path}")
    names = [str(arm.get("robot_name") or arm.get("profile") or "").lower() for arm in arms]
    models = [arm.get("model_config") or {} for arm in arms]
    hand = any(
        "sharpa" in name
        or model.get("end_effector_type") == "dexterous_hand"
        or bool(model.get("hand_joint_names"))
        for name, model in zip(names, models, strict=True)
    )
    if hand:
        return "dual_arx5_dexterous" if len(arms) == 2 else "arx5_dexterous"
    if len(arms) == 2 and all("arx5" in name or name == "x5" for name in names):
        return DUAL_ARX5
    if len(arms) == 1 and (names[0].startswith(("panda", "fr3")) or not names[0]):
        return "panda_gripper"
    raise ValueError(f"unknown layout embodiment for {names}; pass --embodiment explicitly")
