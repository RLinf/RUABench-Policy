"""Select a harvest candidate from its authored, visible USD fruit-skin colour."""

from colorsys import rgb_to_hsv

RED_HUE_DISTANCE_DEG = 10.0
MIN_SATURATION = 0.5


def skin_rgb(mesh):
    from pxr import UsdGeom, UsdShade

    material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
    if material:
        shader, _, _ = material.ComputeSurfaceSource()
        diffuse = shader.GetInput("diffuseColor") if shader else None
        if not diffuse or diffuse.HasConnectedSource() or diffuse.Get() is None:
            raise ValueError(f"Expected a constant skin colour at {mesh.GetPath()}")
        return tuple(diffuse.Get())
    # Helios skins in this task inherit their constant displayColor from Skin.
    color = UsdGeom.PrimvarsAPI(mesh).FindPrimvarWithInheritance("displayColor")
    rgb = color.ComputeFlattened() if color else None
    if rgb is None or len(rgb) != 1:
        raise ValueError(f"Missing a unique skin colour at {mesh.GetPath()}")
    return tuple(rgb[0])


def select_fruit(stage, entities, *, unripe=False):
    from pxr import UsdGeom

    candidates = []
    for entity in entities.values():
        joint = next(
            (
                j
                for j in entity.parameters.get("releasable_connections", ())
                if j["id"] == "pedicel"
            ),
            None,
        )
        if joint is None:
            continue
        fruit = stage.GetPrimAtPath(entity.prim_path + "/Skin/fruit")
        if (
            not fruit
            or not fruit.IsA(UsdGeom.Mesh)
            or UsdGeom.Imageable(fruit).ComputeVisibility() == "invisible"
        ):
            raise ValueError(f"Missing the visible fruit skin on {entity.entity_id}")
        rgb = skin_rgb(fruit)
        hue, saturation, _ = rgb_to_hsv(*rgb)
        red_distance = 360.0 * min(hue, 1.0 - hue)
        candidates.append((red_distance, saturation, entity.entity_id, joint["other_entity"], rgb))

    ripe = [c for c in candidates if c[0] < RED_HUE_DISTANCE_DEG and c[1] > MIN_SATURATION]
    if len(ripe) != 1 or len(candidates) != 3:
        raise ValueError("Expected one red skin among three harvestable fruits")
    selected = (
        min((c for c in candidates if c != ripe[0]), key=lambda c: c[0]) if unripe else ripe[0]
    )
    return {
        "observation": "authored_visible_usd_skin_color",
        "red_hue_distance_deg_below": RED_HUE_DISTANCE_DEG,
        "saturation_above": MIN_SATURATION,
        "selection_rule": "unripe_closest_to_red" if unripe else "unique_ripe_red",
        "fruit_skin_rgb": {c[2]: c[4] for c in candidates},
        "selected_fruit": selected[2],
        "selected_stem": selected[3],
    }
