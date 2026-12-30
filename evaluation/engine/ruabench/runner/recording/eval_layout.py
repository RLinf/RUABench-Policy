"""Portable initial conditions for the single-environment evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.language import episode_instruction, task_language
from ruabench.env.scene.assets import asset_root, inside
from ruabench.task.shared.sampling import episode_random

FILENAME = "eval_layout.json"
PACKAGE = Path(__file__).resolve().parents[2]


class LayoutMismatch(ValueError):
    def __init__(self, differences, *, layout_id=None):
        self.differences = differences
        self.layout_id = layout_id
        super().__init__("evaluation layout mismatch: " + "; ".join(differences))


def write_differences(directory, differences):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "differences.json").write_text(
        _json({"passed": not differences, "differences": differences}) + "\n", encoding="utf-8"
    )


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _asset_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid layout asset path: {relative}")
    return root / path


def _asset_relatives(root):
    """Map resolved files back to their configured bundle, including linked subtrees."""
    links = None

    def relative(path):
        nonlocal links
        if path.is_relative_to(root):
            return path.relative_to(root)
        # Linked copies of an asset directory can themselves link to a shared bundle.
        for parent in path.parents:
            if parent.name == "assets":
                candidate = path.relative_to(parent)
                if (root / candidate).resolve() == path:
                    return candidate
        if links is None:
            links = []
            for directory, dirs, files in os.walk(root):
                for name in (*dirs, *files):
                    entry = Path(directory) / name
                    if entry.is_symlink():
                        links.append((entry.resolve(), entry.relative_to(root)))
            links.sort(key=lambda pair: (-len(pair[0].parts), pair[1]))
        for target, alias in links:
            if path.is_relative_to(target):
                return alias / path.relative_to(target)
        return None

    return relative


def _paths(data, *, decode=False):
    assets = asset_root().resolve()
    asset_relative = _asset_relatives(assets)
    checkout = PACKAGE.parent

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if not isinstance(value, str):
            return value
        if decode:
            if value.startswith("asset://"):
                return str(_asset_path(assets, value.removeprefix("asset://")).resolve())
            if value.startswith("repo://"):
                return str(inside(checkout, value.removeprefix("repo://")))
            return value
        if Path(value).is_absolute() and not value.startswith("/World"):
            path = Path(value).resolve()
            relative = asset_relative(path)
            if relative is not None:
                return "asset://" + relative.as_posix()
            if path.is_relative_to(checkout):
                return "repo://" + path.relative_to(checkout).as_posix()
        return value

    return convert(data)


def _layout_id(data):
    digest = hashlib.sha256(_json(data).encode()).hexdigest()[:20]
    return f"{data['task_id']}-{digest}"


def _approx_equal(left, right, *, abs_tol=1e-9):
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return left.__class__ is right.__class__ and left == right
    if isinstance(left, (int, float, np.number)) and isinstance(right, (int, float, np.number)):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=abs_tol)
    if left.__class__ is not right.__class__:
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _approx_equal(left[k], right[k], abs_tol=abs_tol) for k in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _approx_equal(x, y, abs_tol=abs_tol) for x, y in zip(left, right)
        )
    return left == right


def verify_scene(layout, scene, output):
    """Compare native sampling before constructing any task assets."""
    expected = _paths(layout["scene"])
    actual = _paths(asdict(scene))
    differences = []
    for field in ("label", "rays"):
        if not _approx_equal(expected[field], actual[field]):
            differences.append(f"scene.{field}")
    for field in expected["sampled"].keys() | actual["sampled"].keys():
        if not _approx_equal(expected["sampled"].get(field), actual["sampled"].get(field)):
            differences.append(f"scene.sampled.{field}")
    cross_embodiment = bool(layout.get("_cross_embodiment"))
    saved = {entity["entity_id"]: entity for entity in expected["entities"]}
    sampled = {entity["entity_id"]: entity for entity in actual["entities"]}
    if list(saved) != list(sampled):
        differences.append("scene.entities IDs or order")
    differences.extend(
        f"scene.entities.{name}"
        for name in saved.keys() & sampled.keys()
        if not _approx_equal(saved[name], sampled[name])
        and not (
            cross_embodiment
            and saved[name].get("role") == "robot"
            and sampled[name].get("role") == "robot"
        )
    )
    if differences:
        write_differences(output, sorted(differences))
        raise LayoutMismatch(sorted(differences), layout_id=layout["layout_id"])


def _physics(world, offset):
    state = world.capture_physics()

    def record(value):
        result = {key: tensor.detach().cpu().tolist() for key, tensor in value.items()}
        for row in result["root"]:
            row[:3] = [position - origin for position, origin in zip(row[:3], offset)]
        return result

    def targets(arm):
        return {
            key: arm[key].detach().cpu().tolist() for key in ("position_target", "effort_target")
        } | {"gripper_force": arm["gripper_force"]}

    extras = {
        name: {"physics": record(arm["physics"]), **targets(arm)}
        for name, arm in state.get("extra_robots", {}).items()
    }
    return {
        "robot": record(state["robot"]),
        "objects": [
            {"entity_id": name, "body": field, **record(value)}
            for (name, field), value in state["objects"].items()
        ],
        **targets(state),
        **({"extra_robots": extras} if extras else {}),
    }


def initial_record(slot):
    return {
        "sim_time_s": slot.state["sim_time_s"],
        "physics": _physics(slot.world, slot.offset),
        "appearance": _paths(slot.world.scene.loader.data.get("appearance", {})),
        "instruction": episode_instruction(slot.task),
    }


def capture(slot, initial, *, settle_time_s=None):
    language = task_language(slot.task)
    config = slot.config
    resolved = config.as_dict()
    resolved.pop("policy")
    resolved["run"].pop("output")
    resolved["run"].pop("record_hdf5", None)
    motion = resolved["environment"]["robot"]["motion"]
    for key in ("python", "cache_dir"):
        motion[key] = None
    resolved["environment"]["rendering"]["cache_snapshot"] = None
    if settle_time_s is not None:
        resolved["environment"]["simulation"]["initial_settle_s"] = settle_time_s
    data = {
        **_paths(
            {
                "task_id": config.task_id,
                "source_seed": slot.seed,
                "resolved": resolved,
                "runtime_task": OmegaConf.to_container(config.task, resolve=True),
                "scene": asdict(slot.original),
                "language": {
                    **asdict(language),
                    "index": language.instructions.index(initial["instruction"]),
                    "instruction": initial["instruction"],
                },
            }
        ),
        "physics": initial["physics"],
        "appearance": initial["appearance"],
    }
    return {"layout_id": _layout_id(data), **data}


def _physics_complete(physics):
    def rows(value, width=None):
        return (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], list)
            and (width is None or len(value[0]) == width)
            and all(
                not isinstance(x, (bool, np.bool_))
                and isinstance(x, (int, float, np.integer, np.floating))
                and math.isfinite(x)
                for x in value[0]
            )
        )

    def body(state, *, articulated=False):
        if not rows(state["root"], 13) or not math.isclose(
            math.hypot(*state["root"][0][3:7]), 1.0, abs_tol=1e-4
        ):
            return False
        if articulated or "position" in state or "velocity" in state:
            return rows(state["position"]) and rows(state["velocity"], len(state["position"][0]))
        return True

    def targets(arm):
        return (
            rows(arm["position_target"])
            and rows(arm["effort_target"])
            and math.isfinite(arm["gripper_force"])
        )

    return (
        body(physics["robot"], articulated=True)
        and all(
            body(item) and item["entity_id"] and item["body"] in {"body", "moving", "chain"}
            for item in physics["objects"]
        )
        and len({(item["entity_id"], item["body"]) for item in physics["objects"]})
        == len(physics["objects"])
        and targets(physics)
        and all(
            name and body(arm["physics"], articulated=True) and targets(arm)
            for name, arm in physics.get("extra_robots", {}).items()
        )
    )


def read(path, *, include_source=False):
    layout_id = None
    try:
        source = Path(path).read_bytes()
        raw = json.loads(source)
        identifier = raw.pop("layout_id")
        if identifier == _layout_id(raw):
            layout_id = identifier
        if layout_id is None:
            raise LayoutMismatch(["layout_id does not match the saved contents"])
        data = _paths(raw, decode=True)
        seed = data["source_seed"]
        checkpoint = data["runtime_task"]["_random_state"]
        language = data["language"]
        if (
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
            or checkpoint["seed"] != seed
            or data["scene"]["label"] != data["task_id"]
            or not data["scene"]["entities"]
            or not _physics_complete(data["physics"])
            or not 0 <= language["index"] < len(language["instructions"])
            or language["instructions"][language["index"]] != language["instruction"]
        ):
            raise ValueError("incomplete initial state, instruction or RNG checkpoint")
        episode_random(seed, checkpoint)
        layout = {"layout_id": layout_id, **data}
        return (layout, source) if include_source else layout
    except LayoutMismatch:
        raise
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise LayoutMismatch([f"invalid layout {path}: {error}"], layout_id=layout_id) from error


def publish(path, data, *, valid, outcome, success):
    if data is None or not (valid and outcome == "success" and success):
        return False
    write(path, data)
    return True


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def replay_differences(layout, evidence):
    import numpy as np

    differences = []
    if _paths(layout["appearance"]) != evidence["appearance"]:
        differences.append("appearance")
    if layout["language"]["instruction"] != evidence["instruction"]:
        differences.append("instruction")
    if not math.isclose(evidence["sim_time_s"], 0.0, abs_tol=1e-8):
        differences.append("initial simulation time")

    cross_embodiment = bool(layout.get("_cross_embodiment"))
    expected, actual = layout["physics"], evidence["physics"]
    # Older layouts described only the primary articulation.
    expected_extras = expected.get("extra_robots", {})
    actual_extras = actual.get("extra_robots", {}) if "extra_robots" in expected else {}

    def bodies(state, extras):
        return {
            **({} if cross_embodiment else {("robot", "articulation"): state["robot"]}),
            **{(row["entity_id"], row["body"]): row for row in state["objects"]},
            **{(name, "arm"): row["physics"] for name, row in extras.items()},
        }

    def close(left, right):
        return np.shape(left) == np.shape(right) and np.allclose(left, right, atol=1e-4, rtol=0)

    actual_bodies = bodies(actual, actual_extras)
    expected_bodies = bodies(expected, expected_extras)
    differences.extend(
        f"{key} unexpected" for key in sorted(actual_bodies.keys() - expected_bodies.keys())
    )
    for key, saved in expected_bodies.items():
        restored = actual_bodies.get(key)
        if restored is None:
            differences.append(f"{key} missing")
            continue
        left, right = np.asarray(saved["root"][0]), np.asarray(restored["root"][0])
        q0, q1 = left[3:7], right[3:7]
        dot = abs(np.dot(q0, q1) / (np.linalg.norm(q0) * np.linalg.norm(q1)))
        angle = math.degrees(2 * math.acos(min(1.0, dot)))
        if np.linalg.norm(left[:3] - right[:3]) > 0.001:
            differences.append(f"{key} position")
        is_clutter = isinstance(key, tuple) and ("clutter" in str(key[0]).lower())
        ang_tol = (3.0 if is_clutter else 0.5) if cross_embodiment else 0.1
        if angle > ang_tol:
            differences.append(f"{key} orientation")
        vel_atol = (0.35 if is_clutter else 0.15) if cross_embodiment else 1e-4
        if not np.allclose(left[7:], right[7:], atol=vel_atol, rtol=0):
            differences.append(f"{key} velocity")
        for field in ("position", "velocity"):
            if not close(saved.get(field, []), restored.get(field, [])):
                differences.append(f"{key} joint {field}")
    for field in ("position_target", "effort_target", "gripper_force"):
        if not cross_embodiment and not close(expected[field], actual[field]):
            differences.append(field)
        for name in expected_extras.keys() & actual_extras.keys():
            if not close(expected_extras[name][field], actual_extras[name][field]):
                differences.append(f"{name} {field}")
    return differences
