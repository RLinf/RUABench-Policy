"""Workcell profiles, scene assets, and stage setup."""

import copy
import json
import math
import os
from math import isfinite
from pathlib import Path


def bind_facade(module):
    """Read replaceable facade bindings at call time without importing the facade."""
    global _facade
    _facade = module


def resolve_scene_assets(config, *, sources=None):
    from omegaconf import OmegaConf

    from ruabench.core.config import read_document

    result = copy.deepcopy(config)
    result.entities = [
        _facade.expand_entity(
            OmegaConf.to_container(entity, resolve=True),
            Path.cwd() / "scene.yaml",
            read_document,
            sources,
        )
        for entity in result.entities
    ]
    result.workcell = _facade.resolve_workcell_profile(
        Path(result.workcell_path), read_document, sources
    )
    from ruabench.env.scene.backgrounds import resolve_room

    result.room = resolve_room(result, read_document, sources)
    return result


def _read_workcell_assets(profile, *, conveyor=False):
    relative = profile.get("usd_scene") or (
        "scenes/warehouse/conveyor" if conveyor else "scenes/warehouse/closed"
    )
    folder = Path(profile["asset_library"]) / relative
    manifest = folder / "asset.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"missing workcell asset manifest: {manifest}")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    source = Path(profile.get("usd_scene_asset") or folder / meta["usd"])
    if not source.is_file():
        raise FileNotFoundError(f"missing workcell scene layer: {source}")
    return meta, source


def load_workcell(
    stage,
    profile,
    *,
    conveyor=False,
    conveyor_width_m=None,
    infeed_sensor_local_x_m=None,
    prim_path="/World/Workcell",
):
    """Reference one of the two pre-authored workcell scenes."""
    from ruabench.env.scene.assets import bind_reference, tighten_default_contact_offsets

    meta, source = _facade._read_workcell_assets(profile, conveyor=conveyor)
    bind_reference(stage, prim_path, source, meta["source_prim"])
    tighten_default_contact_offsets(stage.GetPrimAtPath(prim_path), target_offset=0.002)

    def remap(value):
        if isinstance(value, str):
            return value.replace("/World/Workcell", prim_path, 1)
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [remap(item) for item in value]
        return value

    bindings = remap(meta["bindings"])
    if conveyor_width_m is not None:
        from pxr import Gf, Usd, UsdGeom

        if not conveyor or not isfinite(conveyor_width_m) or conveyor_width_m <= 0:
            raise ValueError("conveyor width requires a conveyor and a positive finite width")
        role = bindings["roles"]["conveyor"]
        surface = stage.GetPrimAtPath(role["transport_surface"])
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        width = cache.ComputeWorldBound(surface).ComputeAlignedRange().GetSize()[0]
        if not isfinite(width) or width <= 0:
            raise ValueError("conveyor transport surface must have a positive X extent")
        if not math.isclose(width, conveyor_width_m, abs_tol=1e-7):
            root = UsdGeom.Xformable(stage.GetPrimAtPath(role["bodies"]["root"]))
            root.AddScaleOp(opSuffix="ruabench_width").Set(Gf.Vec3f(conveyor_width_m / width, 1, 1))
    if infeed_sensor_local_x_m is not None:
        from pxr import Gf, UsdGeom

        if not conveyor or not isfinite(infeed_sensor_local_x_m):
            raise ValueError("infeed sensor placement requires a conveyor and a finite X position")
        root = bindings["roles"]["infeed"]["bodies"]["root"]
        sensor = UsdGeom.Xformable(stage.GetPrimAtPath(root + "/sensor"))
        translation = next(
            (
                op
                for op in sensor.GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            ),
            None,
        )
        if translation is None:
            raise ValueError(f"missing infeed sensor translation: {root}/sensor")
        _, y, z = translation.Get()
        translation.Set(Gf.Vec3d(infeed_sensor_local_x_m, y, z))
    return {**bindings, "kind": "usd", "profile": profile}


def resolve_workcell_profile(path, read, sources):
    path = Path(path)
    profile = copy.deepcopy(read(path, sources))
    root = os.environ.get("RUABENCH_WORKCELL_LIBRARY", path.parent / profile["asset_library"])
    profile["asset_library"] = str(Path(root).resolve())
    if profile.get("usd_scene_asset"):
        from ruabench.core.config import resolve_path

        profile["usd_scene_asset"] = resolve_path(
            profile["usd_scene_asset"], path.parent, "workcell.usd_scene_asset"
        )
        if not Path(profile["usd_scene_asset"]).is_file():
            raise FileNotFoundError(f"missing workcell scene layer: {profile['usd_scene_asset']}")
    if profile.get("usd_scene"):
        _facade._read_workcell_assets(profile)
    return profile


read_workcell_assets = _read_workcell_assets
