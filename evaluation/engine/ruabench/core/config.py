"""YAML configuration I/O, path resolution, task layers, validation, and scalar schemas."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from copy import deepcopy
from importlib import import_module
from math import isfinite
from pathlib import Path

import numpy as np
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

# --- YAML I/O and path utilities ---


def resource_root_path() -> Path:
    package = Path(__file__).resolve().parents[1]
    checkout = package.parent
    return (
        checkout
        if (checkout / "assets/scenes/warehouse/configs").is_dir()
        else package / "resources"
    )


class StrictLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key}")
        result[key] = loader.construct_object(v, deep=deep)
    return result


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=StrictLoader)


def keys(value, required, optional=(), context="configuration"):
    if (
        not isinstance(value, (dict, DictConfig))
        or not set(required) <= value.keys()
        or set(value) - set(required) - set(optional)
    ):
        raise ValueError(
            f"Invalid {context} keys; required={sorted(required)}, optional={sorted(optional)}"
        )


def mapping(value, location: str, allowed: set[str]) -> dict:
    if not isinstance(value, (dict, DictConfig)):
        raise ValueError(f"{location} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown {location} fields: {sorted(unknown)}")
    return (
        OmegaConf.to_container(value, resolve=False)
        if isinstance(value, DictConfig)
        else dict(value)
    )


def _atomic_base(base, override, atomic_keys):
    result = deepcopy(base)
    for key, value in override.items():
        if key in atomic_keys:
            result.pop(key, None)
        elif isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _atomic_base(result[key], value, atomic_keys)
    return result


def merge(base: dict, override: dict, *, atomic_keys=()) -> dict:
    if atomic_keys:
        base = _atomic_base(base, override, set(atomic_keys))
    try:
        return OmegaConf.to_container(OmegaConf.merge(base, override), resolve=False)
    except OmegaConfBaseException as error:
        raise ValueError(f"invalid configuration merge: {error}") from error


_DOCUMENT_CACHE: dict[tuple[str, int, int], dict] = {}


def read_document(path, sources=None):
    path = Path(path).resolve()
    if not path.is_file():
        config_root = CONFIG_DIR.resolve()
        if path.is_relative_to(config_root):
            alias = CONFIG_ALIASES.get(path.relative_to(config_root).as_posix())
            if alias is not None:
                path = (config_root / alias).resolve()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _DOCUMENT_CACHE.get(key)
    if cached is None:
        raw = path.read_bytes()
        cached = yaml.load(raw.decode("utf-8"), Loader=StrictLoader)
        if not isinstance(cached, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        if len(_DOCUMENT_CACHE) >= 2048:
            _DOCUMENT_CACHE.clear()
        _DOCUMENT_CACHE[key] = cached
    if sources is not None:
        sources.append({"path": str(path)})
    return deepcopy(cached)


def resolve_path(value, base_dir, location):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{location} must be a nonempty path")
    value = str(value)
    if "${" in value:
        raise ValueError(f"{location} path interpolation is not supported")
    if value.startswith("package://ruabench/"):
        root = Path(__file__).parents[1].resolve()
        path = (root / value.removeprefix("package://ruabench/")).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Package resource path escapes ruabench")
        return str(path)
    path = Path(value).expanduser()
    return str((Path(base_dir) / path).resolve() if not path.is_absolute() else path.resolve())


# --- Configuration paths and task layers ---

CONFIG_GROUPS = (
    "simulation",
    "robot",
    "camera",
    "scene",
    "rendering",
    "runtime",
    "policy",
)
CONFIG_DEFAULTS = (*CONFIG_GROUPS, "realtime_rendering")
CONFIG_DIR = Path(__file__).parent.parent / "configs"
GROUP_DEFAULT_FILES = {
    "simulation": "simulation.yaml",
    "robot": "robots/panda/single.yaml",
    "camera": "cameras/standard.yaml",
    "scene": "scene.yaml",
    "rendering": "rendering/offline.yaml",
    "runtime": "runtime.yaml",
    "policy": "policy.yaml",
}
CONFIG_ALIASES = {
    "robot.yaml": "robots/panda/single.yaml",
    "dual_arm.yaml": "robots/panda/dual.yaml",
    "arx5_sharpa.yaml": "robots/arx5/sharpa_single.yaml",
    "dual_arx5_sharpa.yaml": "robots/arx5/sharpa_dual.yaml",
    "dual_arx5_sharpa_coffee.yaml": "robots/arx5/sharpa_dual.yaml",
    "dual_arx5_sharpa_compliant.yaml": "robots/arx5/sharpa_dual_compliant.yaml",
    "camera.yaml": "cameras/standard.yaml",
    "cameras/fr3_sharpa.yaml": "cameras/fr3_sharpa_wrist.yaml",
    "robots/fr3_sharpa.yaml": "robots/fr3/sharpa.yaml",
    "rendering.yaml": "rendering/offline.yaml",
    "rendering_realtime.yaml": "rendering/realtime_single.yaml",
    "rendering_realtime_bimanual.yaml": "rendering/realtime_bimanual.yaml",
}
PATH_FIELDS = {
    "robot": ("panda_usd", "usd_path", "planner_model", "camera_config"),
    "scene": ("workcell_path",),
    "rendering": ("hdr", "cache_snapshot"),
    "runtime": ("output",),
}


def group_default_path(name, *, config_dir=CONFIG_DIR) -> Path:
    return (config_dir / GROUP_DEFAULT_FILES.get(name, f"{name}.yaml")).resolve()


def config_default_path(name, value, owner, *, config_dir=CONFIG_DIR):
    if not isinstance(value, str) or not value:
        raise ValueError(f"defaults.{name} must name a YAML file")
    mapped = CONFIG_ALIASES.get(value, value)
    if not mapped.startswith((".", "/", "~")):
        candidate = (config_dir / mapped).resolve()
        if candidate.is_relative_to(Path(config_dir).resolve()) and (
            Path(mapped).name == mapped or candidate.is_file()
        ):
            return str(candidate)
    return resolve_path(mapped, owner.parent, f"defaults.{name}")


def prepare_paths(data, group, owner, *, resolve_references, path_fields=PATH_FIELDS):
    if group == "scene" and data.get("schema") == "ruabench.scene_template.v1":
        keys(data, {"schema", "instance"}, context="scene template")
        data = data["instance"]
    result = deepcopy(data)
    base_dir = Path(owner).parent
    for field in path_fields.get(group, ()):
        if field in result:
            result[field] = resolve_path(result[field], base_dir, f"{group}.{field}")
    if group == "robot":
        for row in (result, *result.get("robots", [])):
            model = row.get("model_config")
            if model is None:
                continue
            if isinstance(model, (str, Path)):
                row["model_config"] = resolve_path(model, base_dir, "robot.model_config")
                continue
            model = mapping(model, "robot.model_config", set(model))
            for field in ("usd_path", "planner_file"):
                if field in model:
                    model[field] = resolve_path(
                        model[field], base_dir, f"robot.model_config.{field}"
                    )
            row["model_config"] = model
    if group == "rendering" and result.get("appearance", {}).get("candidates"):
        result["appearance"]["candidates"] = resolve_path(
            result["appearance"]["candidates"], base_dir, "rendering.appearance.candidates"
        )
    if group == "rendering":
        for field in ("directory", "texture"):
            if result.get("background", {}).get(field):
                result["background"][field] = resolve_path(
                    result["background"][field], base_dir, f"rendering.background.{field}"
                )
    if group == "robot" and result.get("motion") is not None:
        for field in ("python", "cache_dir"):
            if field in result["motion"]:
                value = result["motion"][field]
                result["motion"][field] = resolve_path(value, base_dir, f"robot.motion.{field}")
                if field == "python" and value is not None:
                    # Resolving a venv executable symlink selects the base interpreter instead.
                    result["motion"][field] = os.path.abspath(base_dir / Path(value).expanduser())
    if "entities" in result:
        result["entities"] = resolve_references(result["entities"], base_dir)
    if group == "scene":
        if result.get("sources"):
            result["sources"] = resolve_path(result["sources"], base_dir, "scene.sources")
        for declaration in result.get("imports", []):
            declaration["asset_path"] = resolve_path(
                declaration["asset_path"], base_dir, "import.asset_path"
            )
    return result


def prepare_task_layer(
    values,
    owner,
    sources=None,
    *,
    prepare_paths,
    default_path=config_default_path,
    config_defaults=CONFIG_DEFAULTS,
    config_groups=CONFIG_GROUPS,
):
    """Resolve a task layer using the same paths for files and selected pool entries."""
    values = prepare_paths(values, "task", owner, sources)
    if "defaults" in values:
        choices = mapping(values["defaults"], "defaults", set(config_defaults))
        values["defaults"] = {
            name: default_path(name, value, owner) for name, value in choices.items()
        }
    if "overrides" in values:
        groups = mapping(values["overrides"], "overrides", set(config_groups))
        values["overrides"] = {
            name: prepare_paths(mapping(value, name, set(value)), name, owner, sources)
            for name, value in groups.items()
        }
    return values


def prepare_asset_overrides(result, owner, sources, *, expand_entity):
    if "asset_overrides" in result:
        selections = result["asset_overrides"]
        if not isinstance(selections, list):
            raise ValueError("asset_overrides must be a list of entity_id/asset selections")
        for selection in selections:
            keys(selection, {"entity_id", "asset"}, context="asset override")
        result["asset_overrides"] = [
            expand_entity(selection, owner, read_document, sources) for selection in selections
        ]


# --- Task configuration modes ---

INTERACTION_CLUTTER_TASKS = {"BALL-REFLECT-01", "CUP-SEARCH-01", "B-CUP-SEARCH-01"}


def bounds(value, context):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, (int, float, np.integer, np.floating))
            or not isfinite(v)
            for v in value
        )
        or value[0] > value[1]
    ):
        raise ValueError(context + " requires finite [min, max]")
    return value


def symmetric(axes, context, count=2):
    if set(axes) - set("xyz"[:count]):
        raise ValueError(context + " has unsupported axes")
    result = []
    for axis in "xyz"[:count]:
        lo, hi = bounds(axes.get(axis, [0, 0]), context + "." + axis)
        if abs(lo + hi) > 1e-12:
            raise ValueError(context + " must preserve the native symmetric offset")
        result.append(hi)
    return result


def normalize_modes(definition):
    """Do not sample a second layout or change the native RNG sequence."""
    result = deepcopy(definition)
    layout = result.pop("layout", None)
    if layout is not None:
        keys(layout, set(), {"pickup", "objects", "catch", "native"}, "layout")
        parameters = result.setdefault("parameters", {})
        randomization = result.setdefault("randomization", {})

        def put(group, name, value):
            target = result.setdefault(group, {})
            if name in target:
                raise ValueError("duplicate old/new layout setting: " + name)
            target[name] = value

        if "pickup" in layout:
            keys(layout["pickup"], {"offset_m"}, context="layout.pickup")
            put(
                "randomization",
                "pickup_jitter_m",
                symmetric(layout["pickup"]["offset_m"], "pickup offset"),
            )
        if "objects" in layout:
            offsets, positions = {}, {}
            for entity, spec in layout["objects"].items():
                keys(spec, set(), {"offset_m", "position_m"}, "layout object")
                if len(spec) != 1:
                    raise ValueError("layout object requires exactly one position declaration")
                if "offset_m" in spec:
                    offsets[entity] = symmetric(spec["offset_m"], entity + " offset", 3)
                if "position_m" in spec:
                    positions[entity] = {
                        axis: list(bounds(v, entity + "." + axis))
                        for axis, v in spec["position_m"].items()
                    }
            if offsets:
                put("parameters", "position_jitter_m", offsets)
            if positions:
                put("randomization", "position_ranges_m", positions)
        if "catch" in layout:
            spec = layout["catch"]
            keys(spec, {"groups", "cup_id", "cup_yaw_offset_deg"}, context="layout.catch")
            groups, centers, radii = {}, {}, set()
            for name, group in spec["groups"].items():
                keys(
                    group,
                    {"entities", "offset_m"},
                    {"entities", "offset_m", "center_offset_m"},
                    "catch group",
                )
                groups[name] = list(group["entities"])
                radii.update(symmetric(group["offset_m"], "catch " + name))
                if "center_offset_m" in group:
                    centers[name] = group["center_offset_m"]
            if len(radii) != 1:
                raise ValueError("native catch sampler requires equal existing XY bounds")
            lo, hi = bounds(spec["cup_yaw_offset_deg"], "catch cup yaw")
            if lo != -hi:
                raise ValueError("native catch yaw must be symmetric")
            value = {
                "groups": groups,
                "cup_id": spec["cup_id"],
                "xy_range_m": radii.pop(),
                "cup_yaw_deg": hi,
                "appearance_mode": "original",
            }
            if centers:
                value["group_centers_m"] = centers
            put("randomization", "catch_variation", value)
        native = layout.get("native", {})
        keys(native, set(), {"parameters", "randomization"}, "native layout sampler")
        for group, values in native.items():
            for name, value in values.items():
                put(group, name, value)
        # Keep declarations stable even for a fixed task.
        result["parameters"], result["randomization"] = parameters, randomization

    appearance = result.pop("appearance", None)
    if appearance is not None:
        keys(appearance, {"enabled"}, {"enabled", "profile", "reason"}, "appearance")
        if not isinstance(appearance["enabled"], (bool, np.bool_)):
            raise ValueError("appearance.enabled must be boolean")
        if appearance["enabled"]:
            if appearance.get("profile") != "catch_surfaces":
                raise ValueError("appearance profile has no validated surface adapter")
            catch = result.get("randomization", {}).get("catch_variation")
            if catch is None:
                raise ValueError("catch appearance requires the existing catch sampler")
            catch["appearance_mode"] = "randomized"
    distractors = result.pop("distractors", None)
    if distractors is not None:
        if not isinstance(distractors["enabled"], (bool, np.bool_)):
            raise ValueError("distractors.enabled must be boolean")
        if not distractors["enabled"]:
            keys(distractors, {"enabled"}, {"enabled", "reason"}, "distractors")
        elif distractors.get("profile") == "background_clutter":
            if "assets" not in distractors:
                raise ValueError("background clutter pool must be prepared before normalization")
            result.setdefault("parameters", {})["background_clutter"] = distractors
        elif distractors.get("profile") == "steak_tabletop":
            if result["task_id"] != "PANCAKE-FLIP-01":
                raise ValueError("steak_tabletop distractors require PANCAKE-FLIP-01")
            pool = distractors.get("pool", {})
            if not pool or any("entity" not in item for item in pool.values()):
                raise ValueError(
                    "tabletop distractor recipes must be prepared before normalization"
                )
            result.setdefault("parameters", {})["tabletop_distractors"] = distractors
        else:
            if (
                result.get("task_id") not in INTERACTION_CLUTTER_TASKS
                or distractors.get("profile") != "interaction_clutter"
            ):
                raise ValueError("extra distractors require an approved placement adapter")
            if "assets" not in distractors:
                raise ValueError(
                    "interaction clutter pool must be resolved before mode normalization"
                )
            result.setdefault("parameters", {})["clutter"] = {
                key: value for key, value in distractors.items() if key != "enabled"
            }
    lighting = result.get("lighting")
    if lighting is not None:
        keys(lighting, {"enabled"}, {"enabled", "intensity_scale", "reason"}, "lighting")
        if not isinstance(lighting["enabled"], (bool, np.bool_)):
            raise ValueError("lighting.enabled must be boolean")
        if lighting["enabled"]:
            lo, _ = bounds(lighting.get("intensity_scale"), "lighting.intensity_scale")
            if lo <= 0:
                raise ValueError("light intensity scale must stay positive")
    return result


def sample_lighting(declaration, seed, fill_count, *, rng):
    """Sample fill lights; shared HDR intensity comes from rendering.background."""
    if declaration is None or not declaration["enabled"]:
        return None
    lo, hi = declaration["intensity_scale"]
    return {
        "seed": seed,
        "fill": [rng.uniform(lo, hi) for i in range(fill_count)],
    }


# --- Task & group loaders ---

TASK_KEYS = {
    "task_id",
    "defaults",
    "parameters",
    "randomization",
    "entities",
    "asset_overrides",
    "asset_pool",
    "asset_adaptations",
    "asset_aliases",
    "layout",
    "appearance",
    "lighting",
    "distractors",
    "expert",
    "overrides",
}


def task_source(path, variant=None):
    """Resolve a task YAML and, during migration, an old variant filename."""
    path = Path(path)
    if (
        path.name != "task.yaml"
        and path.suffix == ".yaml"
        and not path.is_file()
        and path.with_name("task.yaml").is_file()
    ):
        prefix = path.stem.removeprefix("task_").removeprefix("task.")
        variant = prefix if variant is None else f"{prefix}_{variant}"
        path = path.with_name("task.yaml")
    return path, variant


def read_task_layers(path, sources=None, variant=None):
    path, variant = task_source(path, variant)
    document = deepcopy(read_document(path, sources))
    variants = document.pop("variants", {})
    values = mapping(document, "task definition", TASK_KEYS)
    keys(values, {"task_id"}, TASK_KEYS, "task")
    layers = []
    inherit = True
    if variant is not None:
        if not re.fullmatch(r"[a-zA-Z0-9_]+", variant):
            raise ValueError("variant must be a simple name")
        if variant in variants:
            selected = deepcopy(variants[variant])
        else:
            overlay = path.with_name(f"{path.stem}_{variant}{path.suffix}")
            if not overlay.is_file():
                raise ValueError(f"unknown task variant: {variant}")
            selected = deepcopy(read_document(overlay, sources))
        seen = {variant}
        while True:
            inherit = selected.pop("inherit", True)
            selected = mapping(selected, "task variant", TASK_KEYS)
            if selected.get("task_id", document["task_id"]) != document["task_id"]:
                raise ValueError("variant cannot change task_id")
            layers.append(selected)
            if not isinstance(inherit, str):
                break
            if inherit not in variants or inherit in seen:
                raise ValueError(f"invalid task variant parent: {inherit}")
            seen.add(inherit)
            selected = deepcopy(variants[inherit])
    if inherit:
        yield path, values
    elif layers:
        keys(layers[-1], {"task_id"}, TASK_KEYS, "task profile")
    for layer in reversed(layers):
        yield path, layer


def load_task_definition(
    path: Path, sources: list | None = None, variant=None, *, prepare_layer
) -> dict:
    definition = {}
    for owner, values in read_task_layers(path, sources, variant):
        if "distractors" in values and "task_id" not in values:
            values = {**values, "task_id": definition["task_id"]}
        values = prepare_layer(values, owner, sources)
        if values.get("distractors", {}).get("enabled") is False:
            # An explicit off switch replaces the prepared pool, not just its flag.
            definition.pop("distractors", None)
        definition = merge(definition, values, atomic_keys={"asset"})
    return normalize_modes(definition)


def group_loader():
    """Reuse YAML loads within one resolution while keeping path preparation per layer."""
    cache = {}

    def load(path):
        path = Path(path).resolve()
        if path not in cache:
            cache[path] = OmegaConf.load(path)
        return cache[path]

    return load


def group_paths(name, selected, args, *, config_dir, mode):
    defaults = group_default_path(name, config_dir=config_dir)
    chosen = Path(selected[name]).resolve() if name in selected else defaults
    if name in {"runtime", "robot", "camera"} and args.get(f"{name}_config") is not None:
        chosen = Path(args[f"{name}_config"]).resolve()
    realtime_rendering = selected.get("realtime_rendering")
    if name == "rendering" and mode == "realtime" and realtime_rendering:
        return defaults, Path(realtime_rendering), chosen
    return defaults, chosen


def load_group_layers(name, paths, sources, *, load, prepare_paths):
    layers = []
    for path in dict.fromkeys(paths):
        config = load(path)
        if not isinstance(config, DictConfig):
            raise ValueError(f"configuration must be a mapping: {path}")
        layers.append(prepare_paths(config, name, path))
        sources.append({"path": str(path)})
    return layers


# --- Device-role placements ---


def device_placements(path=None, *, expert=True, sources=None):
    """Read role pools once and resolve each group's visible CUDA ordinals."""
    path = Path(path).resolve() if path is not None else CONFIG_DIR / "devices.yaml"
    config = read_document(path, sources)
    if not isinstance(config, dict) or set(config) - {"devices", "groups"}:
        raise ValueError("device config accepts devices and optional groups")
    devices = config.get("devices")
    if not isinstance(devices, dict) or set(devices) - {"env", "render", "model", "render_pool"}:
        raise ValueError("devices must contain env, render and optional model")

    def gpu_list(role, *, required=True):
        values = devices.get(role, [])
        if (
            not isinstance(values, list)
            or (required and not values)
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 0
                for value in values
            )
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"devices.{role} must be a list of unique nonnegative CUDA ordinals")
        return values

    physics = devices.get("env")
    if physics != "cpu":
        physics = gpu_list("env")
    render = gpu_list("render")
    model = gpu_list("model", required=expert)
    count = config.get("groups", len(render) if physics == "cpu" else len(physics))
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("groups must be a positive integer")
    placements = [
        {
            "physics_gpu": None if physics == "cpu" else physics[group % len(physics)],
            "render_gpu": render[group % len(render)],
            "model_gpu": model[group % len(model)] if model else None,
        }
        for group in range(count)
    ]
    roles = {"env": physics, "render": render, "model": model}
    if "render_pool" in devices:
        pool = devices["render_pool"]
        if count != 1 or not isinstance(pool, list) or len(pool) < 2:
            raise ValueError("devices.render_pool requires one group and at least two workers")
        gpu_ids = []
        cpu_owners = set()
        for worker in pool:
            if not isinstance(worker, dict) or set(worker) - {"gpu", "cpus"}:
                raise ValueError("render pool workers accept gpu and optional cpus")
            gpu, cpus = worker.get("gpu"), worker.get("cpus", [])
            if (
                isinstance(gpu, (bool, np.bool_))
                or not isinstance(gpu, (int, np.integer))
                or gpu < 0
                or gpu in gpu_ids
            ):
                raise ValueError("render pool GPU ordinals must be unique nonnegative integers")
            if (
                not isinstance(cpus, list)
                or any(
                    isinstance(cpu, (bool, np.bool_))
                    or not isinstance(cpu, (int, np.integer))
                    or cpu < 0
                    for cpu in cpus
                )
                or len(cpus) != len(set(cpus))
                or cpu_owners.intersection(cpus)
            ):
                raise ValueError("render pool CPU sets must contain distinct nonnegative integers")
            gpu_ids.append(gpu)
            cpu_owners.update(cpus)
        reserved = {placements[0]["physics_gpu"], placements[0]["model_gpu"]}
        if gpu_ids[0] != render[0] or reserved.intersection(gpu_ids):
            raise ValueError("render pool starts with devices.render[0] and uses dedicated GPUs")
        roles["render_pool"] = pool
        placements[0]["render_pool"] = pool
    return roles, placements


# --- Merged configuration validation ---


def check_inputs(
    objects, *, resolve_method_kind, validate_render_phase, validate_time_scale, difficulty_metadata
):
    fields = {
        "simulation": {
            "device": str,
            "physics_hz": int,
            "eval_hz": int,
            "solver_batch_size": int,
            "contact_sensor": bool,
            "tactile_feedback": bool,
            "profile_timing": bool,
            "initial_settle_s": float,
            "physx": dict,
        },
        "robot": {
            "panda_usd": str,
            "joint_control_hz": int,
            "position_m": list,
            "gripper_mode": str,
            "gripper_step_m": float,
            "arm_stiffness": float,
            "arm_damping": float,
        },
        "camera": {
            "enabled": bool,
            "depth": bool,
            "wrist": dict,
            "view": str,
            "width": int,
            "height": int,
            "frequency_hz": int,
            "position_m": list,
            "target_m": list,
            "orientation_wxyz": list,
            "up_vector": list,
            "vertical_fov_degrees": float,
        },
        "scene": {
            "kind": str,
            "imports": list,
            "workcell_path": str,
            "workcell": dict,
            "conveyor_width_m": float,
            "bindings": dict,
            "entities": list,
        },
        "rendering": {
            "gpu_id": int,
            "hdr": str,
            "cache_snapshot": str,
            "submission_phase_s": float,
            "fill_lights": list,
            "settings": dict,
            "appearance": dict,
            "background": dict,
        },
        "runtime": {
            "evaluation_method": str,
            "evaluation_method_kind": str,
            "evaluation_checkpoint": str,
            "record_hdf5": bool,
            "expert_position_only": bool,
            "expert_on_control_clock": bool,
            "finish_expert_after_success": bool,
            "output": str,
            "seed": int,
            "num_envs": int,
            "seeds": list,
            "parallel_physics_threads": int,
            "parallel_planners": int,
            "control_hz": int,
            "max_lag_s": float,
            "realtime_overrun_grace_s": float,
            "max_image_age_s": float,
            "max_sim_time_s": float,
            "max_env_steps": int,
            "mode": str,
            "time_scale": float,
            "difficulty": str,
        },
        "policy": {"kind": str, "delay_s": float, "factory": str},
    }
    nullable = {
        "runtime.evaluation_method",
        "runtime.evaluation_method_kind",
        "runtime.evaluation_checkpoint",
        "policy.factory",
        "simulation.physx",
        "simulation.solver_batch_size",
        "robot.panda_usd",
        "camera.position_m",
        "camera.target_m",
        "camera.orientation_wxyz",
        "camera.vertical_fov_degrees",
        "scene.workcell_path",
        "scene.workcell",
        "scene.conveyor_width_m",
        "rendering.hdr",
        "rendering.cache_snapshot",
        "rendering.submission_phase_s",
        "rendering.settings",
        "runtime.output",
        "runtime.max_image_age_s",
        "runtime.seeds",
        "runtime.difficulty",
    }
    for group, requirements in fields.items():
        config = objects[group]
        if group == "runtime":
            keys(config, set(requirements), context="runtime")
        elif missing := requirements.keys() - config.keys():
            raise ValueError(f"missing {group} fields: {sorted(missing)}")
        for name, expected in requirements.items():
            value, location = config[name], f"{group}.{name}"
            if value is None and location in nullable:
                continue
            allowed = {
                float: (int, float, np.integer, np.floating),
                int: (int, np.integer),
                bool: (bool, np.bool_),
                list: (list, ListConfig),
                dict: (dict, DictConfig),
            }.get(expected, (expected,))
            if (expected in (int, float) and isinstance(value, (bool, np.bool_))) or not isinstance(
                value, allowed
            ):
                raise ValueError(
                    f"{location} must be {expected.__name__}, got {type(value).__name__}"
                )
            if (
                not isinstance(value, (bool, np.bool_))
                and isinstance(value, (int, float, np.integer, np.floating))
                and not math.isfinite(value)
            ):
                raise ValueError(f"{location} must be finite")
    resolve_method_kind(objects.runtime.evaluation_method_kind, factory=objects.policy.factory)
    validate_render_phase(objects.rendering.submission_phase_s, objects.camera.frequency_hz)
    time_scale = validate_time_scale(objects.runtime.time_scale, mode=objects.runtime.mode)
    if objects.runtime.difficulty is not None:
        difficulty_metadata(
            mode=objects.runtime.mode,
            time_scale=time_scale,
            preset=objects.runtime.difficulty,
        )
    if (
        objects.rendering.submission_phase_s is not None
        and objects.runtime.mode == "realtime"
        and abs(time_scale - 1.0) > 1e-12
    ):
        raise ValueError("rendering.submission_phase_s requires runtime.time_scale == 1.0")
    if objects.runtime.realtime_overrun_grace_s < 0:
        raise ValueError("runtime.realtime_overrun_grace_s must be nonnegative")
    image_age_budget = objects.runtime.max_image_age_s
    if image_age_budget is not None and image_age_budget <= 0:
        raise ValueError("runtime.max_image_age_s must be positive")
    eval_hz = objects.simulation.eval_hz
    physics_hz = objects.simulation.physics_hz
    if eval_hz <= 0 or physics_hz % eval_hz != 0:
        raise ValueError(
            f"simulation.eval_hz ({eval_hz}) must positively divide simulation.physics_hz ({physics_hz})"
        )
    if objects.runtime.finish_expert_after_success and (
        objects.runtime.num_envs != 1 or objects.policy.kind != "expert"
    ):
        raise ValueError("finish_expert_after_success requires a single-environment expert run")
    if objects.scene.kind not in {"warehouse", "laboratory", "home"}:
        raise ValueError("scene.kind must be warehouse, laboratory or home")
    if objects.robot.arm_stiffness <= 0:
        raise ValueError("robot.arm_stiffness must be positive")
    if objects.robot.arm_damping < 0:
        raise ValueError("robot.arm_damping must be nonnegative")
    for group, name, length in (
        ("robot", "position_m", 3),
        ("camera", "position_m", 3),
        ("camera", "target_m", 3),
        ("camera", "up_vector", 3),
        ("camera", "orientation_wxyz", 4),
    ):
        value = objects[group][name]
        if value is not None and (
            len(value) != length
            or any(
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, float, np.integer, np.floating))
                or not math.isfinite(v)
                for v in value
            )
        ):
            raise ValueError(f"{group}.{name} requires {length} finite numbers")
    for index, light in enumerate(objects.rendering.fill_lights):
        keys(
            light,
            {"intensity", "exposure", "width_m", "height_m", "position_m", "orientation_wxyz"},
            context=f"rendering.fill_lights[{index}]",
        )


def validate_recording(camera):
    if camera.enabled and (camera.width % 2 or camera.height % 2):
        raise ValueError("H.264 recording requires even camera dimensions")


# --- Scalar & vector schema checks ---

_BOOL = (bool, np.bool_)
_INT = (int, np.integer)
_REAL = (*_INT, float, np.floating)


def _bounded(value, name, min_value, max_value, positive, non_negative):
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if non_negative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")
    return value


def as_float(
    value, name, *, min_value=None, max_value=None, positive=False, non_negative=False
) -> float:
    if isinstance(value, _BOOL) or not isinstance(value, _REAL):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return _bounded(result, name, min_value, max_value, positive, non_negative)


def as_int(
    value, name, *, min_value=None, max_value=None, positive=False, non_negative=False
) -> int:
    if isinstance(value, _BOOL) or not isinstance(value, _INT):
        raise ValueError(f"{name} must be an integer")
    return _bounded(int(value), name, min_value, max_value, positive, non_negative)


def as_bool(value, name) -> bool:
    if not isinstance(value, _BOOL):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def as_vec(value, length, name, *, dtype=float) -> tuple[float, ...]:
    """Validate a flat numeric vector before conversion, preserving integer strictness."""
    if isinstance(value, np.ndarray):
        valid_shape = value.shape == (length,)
    else:
        valid_shape = isinstance(value, (list, tuple)) and len(value) == length
    if not valid_shape:
        raise ValueError(f"{name} must be a vector of length {length}")

    target = np.dtype(dtype)
    if target.kind in "iu":
        limits = np.iinfo(target)
        return tuple(
            as_int(v, f"{name}[{i}]", min_value=limits.min, max_value=limits.max)
            for i, v in enumerate(value)
        )
    if target.kind != "f":
        raise ValueError(f"{name} requires a real numeric dtype")
    result = tuple(as_float(v, f"{name}[{i}]") for i, v in enumerate(value))
    if target == np.dtype(float):
        return result
    with np.errstate(over="ignore"):
        result = tuple(float(target.type(v)) for v in result)
    if not all(map(isfinite, result)):
        raise ValueError(f"{name} must remain finite after conversion to {target}")
    return result


def as_vec2(value, name) -> tuple[float, float]:
    return as_vec(value, 2, name)


def as_vec3(value, name) -> tuple[float, float, float]:
    return as_vec(value, 3, name)


def as_quat_wxyz(value, name) -> tuple[float, float, float, float]:
    """Validate components without normalizing or reordering them."""
    return as_vec(value, 4, name)


def as_range(value, name, *, allow_equal=True) -> tuple[float, float]:
    lo, hi = as_vec2(value, name)
    if lo > hi or (lo == hi and not allow_equal):
        order = "nondecreasing" if allow_equal else "strictly increasing"
        raise ValueError(f"{name} must be an {order} [min, max] range")
    return lo, hi


def reject_unknown_keys(mapping, allowed, context):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{context} must be a mapping")
    unknown = set(mapping).difference(allowed)
    if unknown:
        raise ValueError(f"unknown {context} fields: {sorted(unknown, key=str)}")


# --- Deferred task registry hooks ---

_registry = None
_declarations = None


def register_task_registry(registry, declarations):
    global _registry, _declarations
    _registry, _declarations = registry, declarations


def get_task_registry():
    if _registry is None:
        # Importing the registry installs both services, even when the session loads first.
        import_module("ruabench.task.registry")
    return _registry


def get_task_declarations():
    get_task_registry()
    return _declarations


# --- Deferred episode resolver hook ---

_episode_resolver = None


def register_episode_resolver(resolver):
    """Supply the runtime episode resolver without importing runtime/runner from lower layers."""
    global _episode_resolver
    _episode_resolver = resolver


def get_episode_resolver():
    if _episode_resolver is None:
        # Importing runner.config installs the resolver even when a composed task loads first.
        import_module("ruabench.runner.config")
    return _episode_resolver
