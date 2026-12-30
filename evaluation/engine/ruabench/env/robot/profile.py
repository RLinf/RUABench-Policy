"""Shared robot profile and model declaration parsing."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class RobotProfile:
    name: str
    asset_id: str
    tool_frame: str
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    contact_links: tuple[str, ...]
    contact_link_groups: dict[str, str]
    body_paths: dict[str, str]
    open_hand_positions: tuple[float, ...]
    initial_joint_positions: dict[str, float]
    planner_model: str | None
    gripper_max_width_m: float | None
    hand_joint_units: str
    articulation_factory: Callable = field(repr=False, compare=False)
    supports_task_expert: bool = False
    collision_exclusions: tuple[tuple[str, str], ...] = ()

    @property
    def supports_gripper_width(self):
        return self.gripper_max_width_m is not None

    def build_articulation_cfg(self, usd_path):
        """Import the SDK only when constructing a live simulator articulation."""
        return self.articulation_factory(usd_path)


MODEL_FILES = {
    "arx5": "arm.yaml",
    "arx5_compact": "arm_compact.yaml",
    "x5": "arm.yaml",
    "arx5_sharpa_left": "sharpa_left.yaml",
    "arx5_sharpa_right": "sharpa_right.yaml",
    "arx5_sharpa_left_compliant": "sharpa_left_compliant.yaml",
    "arx5_sharpa_right_compliant": "sharpa_right_compliant.yaml",
}
MANAGERS = {"harvest_shears": ("ruabench.env.robot.profiles.harvest_shears", "HarvestShearRobot")}
MODEL_DIR = Path(__file__).resolve().parents[2] / "configs" / "robots" / "arx5"


def _apply_solver_iteration_overrides(config, data):
    pos_iterations = config.get("solver_position_iteration_count")
    if pos_iterations is not None:
        if (
            isinstance(pos_iterations, (bool, np.bool_))
            or not isinstance(pos_iterations, (int, np.integer))
            or not 1 <= pos_iterations <= 255
        ):
            raise ValueError("solver_position_iteration_count must be an integer from 1 to 255")
        data["solver_position_iteration_count"] = pos_iterations
    vel_iterations = config.get("solver_velocity_iteration_count")
    if vel_iterations is not None:
        if (
            isinstance(vel_iterations, (bool, np.bool_))
            or not isinstance(vel_iterations, (int, np.integer))
            or not 0 <= vel_iterations <= 255
        ):
            raise ValueError("solver_velocity_iteration_count must be an integer from 0 to 255")
        data["solver_velocity_iteration_count"] = vel_iterations
    return data


def resolve_model_config(
    config,
    *,
    get_panda_profile: Callable[[], RobotProfile],
    model_dir=MODEL_DIR,
    model_files=MODEL_FILES,
    managers=MANAGERS,
    load_yaml=None,
    resolve_model_path=None,
):
    """Resolve authored model settings without knowing the concrete embodiments."""
    from omegaconf import OmegaConf

    from ruabench.core.config import read_yaml, resolve_path

    load_yaml = read_yaml if load_yaml is None else load_yaml
    resolve_model_path = resolve_path if resolve_model_path is None else resolve_model_path
    name = config.get("robot_name", "panda")
    declaration = config.get("model_config")
    if name == "panda" and declaration is None:
        profile = get_panda_profile()
        usd = config.get("panda_usd") or config.get("usd_path")
        if not usd:
            defaults = model_dir.parent / "panda" / "single.yaml"
            usd = resolve_model_path(
                load_yaml(defaults)["panda_usd"], defaults.parent, "robot.panda_usd"
            )
        return _apply_solver_iteration_overrides(
            config,
            {
                "name": profile.name,
                "usd_path": usd,
                "arm_joint_names": list(profile.arm_joint_names),
                "tool_frame": profile.tool_frame,
                "finger_joint_names": list(profile.hand_joint_names),
                "finger_links": list(profile.contact_links),
                "gripper_max_width_m": profile.gripper_max_width_m,
                "planner_model": profile.planner_model,
            },
        )
    if name not in model_files and not declaration:
        raise ValueError(f"Unknown robot_name: {name}")
    if isinstance(declaration, Mapping):
        data = (
            OmegaConf.to_container(declaration, resolve=True)
            if OmegaConf.is_config(declaration)
            else dict(declaration)
        )
        base_dir = Path.cwd()
    else:
        path = Path(declaration) if declaration else model_dir / model_files[name]
        data = load_yaml(path)
        base_dir = path.parent
    data["usd_path"] = resolve_model_path(data["usd_path"], base_dir, "robot.usd_path")
    if data.get("planner_file"):
        planner = resolve_model_path(data["planner_file"], base_dir, "robot.planner_file")
        if not Path(planner).is_file():
            raise FileNotFoundError(f"Missing robot.planner_file: {planner}")
        data["planner_model"] = planner
    if "manager" in data and data["manager"] not in managers:
        raise ValueError(f"Unknown robot manager: {data['manager']}")
    if data["name"] == "panda" and config.get("panda_usd"):
        data["usd_path"] = config["panda_usd"]
    return _apply_solver_iteration_overrides(config, data)


def arm_configs(config):
    if not config.get("robots"):
        return {config.get("robot_id", "panda"): config}
    from omegaconf import OmegaConf

    base = OmegaConf.to_container(config, resolve=True)
    base.pop("robots")
    result = {}
    for index, row in enumerate(config.robots):
        name = row.get(
            "arm_id", ("left", "right")[index] if len(config.robots) == 2 else f"arm{index}"
        )
        if name in result:
            raise ValueError(f"Duplicate arm_id: {name}")
        data = dict(base)
        data.update(OmegaConf.to_container(row, resolve=True))
        data.update(
            robot_id=name,
            position_m=list(row.default_root_pos),
            orientation_wxyz=list(row.get("default_root_rot", [1, 0, 0, 0])),
            prim_path=f"/World/Robots/{name}",
        )
        result[name] = OmegaConf.create(data)
    return result
