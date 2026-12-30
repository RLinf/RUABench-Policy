"""Stamp print geometry, visible ink coverage and sheet marks."""


def print_frame(api, info):
    return api._print_frame(
        tuple(tuple(p) for p in info["footprint_xy_m"]), info["face_center_m"][2]
    )


def compute_print_frame(api, points, z):
    candidates = []
    for a, b in zip(points, points[1:] + points[:1]):
        if a == b:
            continue
        yaw = (api.atan2(b[1] - a[1], b[0] - a[0]) + api.pi / 4) % (api.pi / 2) - api.pi / 4
        c, s = api.cos(yaw), api.sin(yaw)
        local = [(c * x + s * y, -s * x + c * y) for x, y in points]
        lo = [min(p[i] for p in local) for i in (0, 1)]
        hi = [max(p[i] for p in local) for i in (0, 1)]
        size = [hi[i] - lo[i] for i in (0, 1)]
        candidates.append((size[0] * size[1], abs(yaw), yaw, lo, hi, size))
    if not candidates:
        raise ValueError("print outline must enclose an area")
    _, _, yaw, lo, hi, size = min(candidates)
    if min(size) <= 0:
        raise ValueError("print outline must enclose an area")
    c, s = api.cos(yaw), api.sin(yaw)

    def stamp_point(x, y):
        return [c * x - s * y, s * x + c * y, z]

    return dict(
        yaw_rad=yaw,
        size_xy_m=size,
        center_m=stamp_point((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2),
        corners_m=[
            stamp_point(x, y)
            for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))
        ],
    )


def ink_command(api, ink, paper_id, part_id):
    clipped = api._clip_ink(ink["footprint_paper_xy_m"])
    if not clipped:
        return api.VisualCommand(paper_id, part_id, opacity=0.0)
    cx, cy = ink["center_xy_m"]
    yaw = ink["yaw_rad"]
    c, s = api.cos(yaw), api.sin(yaw)
    points = tuple(
        (c * (p[0] - cx) + s * (p[1] - cy), -s * (p[0] - cx) + c * (p[1] - cy), 0.0)
        for p in clipped
    )
    return api.VisualCommand(
        paper_id,
        part_id,
        translation=(cx, cy, 0.00518),
        orientation_wxyz=(api.cos(yaw / 2), 0, 0, api.sin(yaw / 2)),
        mesh_points=points,
        mesh_uvs=tuple(p[2:] for p in clipped),
    )


def ink_pattern(bundle):
    import json
    from pathlib import Path

    import numpy as np
    from PIL import Image

    bundle = Path(bundle)
    spec = json.loads((bundle / "metadata.json").read_text())["ink_pattern"]
    image = np.asarray(Image.open(bundle / spec["texture"]).convert("RGB"))
    alpha = np.clip(
        spec["opacity_green_bias"]
        + spec["opacity_green_scale"] * image[:, :, 1].astype(float) / 255,
        0,
        1,
    )
    alpha[alpha < spec["opacity_threshold"]] = 0
    rows, cols = np.nonzero(alpha)
    if not len(rows):
        raise ValueError("Ink pattern has no visible area")
    h, w = alpha.shape
    uv = np.column_stack(((cols + 0.5) / w, 1 - (rows + 0.5) / h))
    return uv, alpha[rows, cols] / (w * h)


def ink_coverage(api, corners, target, pattern):
    import numpy as np

    uv, weights = pattern
    q = np.asarray(corners, dtype=float)
    axes = np.array([q[1] - q[0], q[3] - q[0]])
    points = q[0] + np.asarray(uv) @ axes
    c, s = api.cos(target["yaw_rad"]), api.sin(target["yaw_rad"])
    local = (points - target["xy_m"]) @ np.array([[c, -s], [s, c]])
    inside = np.all(np.abs(local) <= np.asarray(target["size_xy_m"]) / 2 + 1e-12, axis=1)
    on_paper = np.all(np.abs(points) <= np.array([0.105, 0.074]) + 1e-12, axis=1)
    total = float(weights.sum())
    determinant = abs(float(np.linalg.det(axes)))
    return dict(
        outside_fraction=max(0.0, min(1.0, 1 - float(weights[inside].sum()) / total)),
        outside_paper_fraction=max(0.0, min(1.0, 1 - float(weights[on_paper].sum()) / total)),
        visible_ink_area_m2=determinant * total,
    )


def clip_ink(api, corners):
    polygon = [(*p, *uv) for p, uv in zip(corners, ((0, 0), (1, 0), (1, 1), (0, 1)))]
    for axis, edge, sign in ((0, -0.105, -1), (0, 0.105, 1), (1, -0.074, -1), (1, 0.074, 1)):
        result = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            ina, inb = sign * (a[axis] - edge) <= 0, sign * (b[axis] - edge) <= 0
            if ina:
                result.append(a)
            if ina != inb:
                t = (edge - a[axis]) / (b[axis] - a[axis])
                result.append(tuple(a[i] + t * (b[i] - a[i]) for i in range(4)))
        polygon = []
        for point in result:
            if not polygon or max(abs(point[i] - polygon[-1][i]) for i in (0, 1)) > 1e-12:
                polygon.append(point)
        if len(polygon) > 1 and max(abs(polygon[0][i] - polygon[-1][i]) for i in (0, 1)) <= 1e-12:
            polygon.pop()
        if len(polygon) < 3:
            return ()
    return tuple(polygon + [polygon[-1]] * (8 - len(polygon)))


def rotate(r, p):
    return [sum(r[i][j] * p[j] for j in range(3)) for i in range(3)]


def relative(r, p):
    return [sum(r[j][i] * p[j] for j in range(3)) for i in range(3)]


def wrap(api, a):
    return (a + api.pi) % (2 * api.pi) - api.pi


def stamp_world_geometry(api, item, info):
    frame = api.print_frame(info)
    rotation, position = item["rotation"], item["position"]
    center_offset = api.rotate(rotation, frame["center_m"])
    center = [position[i] + center_offset[i] for i in range(3)]
    corners = []
    for point in frame["corners_m"]:
        offset = api.rotate(rotation, point)
        corners.append([position[i] + offset[i] for i in range(3)])
    yaw = frame["yaw_rad"]
    xaxis = api.rotate(rotation, [api.cos(yaw), api.sin(yaw), 0])
    velocity = item.get("link_velocity", item["velocity"])
    omega = item.get("angular_velocity", [0, 0, 0])
    face_velocity = [
        velocity[0] + omega[1] * center_offset[2] - omega[2] * center_offset[1],
        velocity[1] + omega[2] * center_offset[0] - omega[0] * center_offset[2],
        velocity[2] + omega[0] * center_offset[1] - omega[1] * center_offset[0],
    ]
    return frame, center, corners, xaxis, face_velocity


def evidence(api, state, info, target, paper_id, *, stamp_geometry):
    item, paper = (state["entities"][k] for k in ("part0", paper_id))
    paths = state["assembly"]["paths"]
    if stamp_geometry is None:
        stamp_geometry = api._stamp_world_geometry(item, info)
    frame, center_world, corners, xaxis_world, face_velocity = stamp_geometry
    center = api.relative(
        paper["rotation"], [center_world[i] - paper["position"][i] for i in range(3)]
    )
    projected = []
    paper_points = []
    c, s = api.cos(target["yaw_rad"]), api.sin(target["yaw_rad"])
    for point in corners:
        q = api.relative(paper["rotation"], [point[i] - paper["position"][i] for i in range(3)])
        paper_points.append(q[:2])
        dx, dy = q[0] - target["xy_m"][0], q[1] - target["xy_m"][1]
        projected.append([c * dx + s * dy, -s * dx + c * dy])
    margins = [target["size_xy_m"][i] / 2 - abs(p[i]) for p in projected for i in (0, 1)]
    on_paper = all(abs(p[0]) <= 0.105 and abs(p[1]) <= 0.074 for p in paper_points)
    stamp_root = paths["part0"] + "/"
    contact_names = [
        path.removeprefix(stamp_root)
        for path in api.touching_paths(
            state,
            (stamp_root + name for name in info["print_colliders"]),
            paths[paper_id] + "/paper_surface",
        )
    ]
    normal = api.relative(paper["rotation"], [item["rotation"][i][2] for i in range(3)])
    tilt = api.acos(max(-1, min(1, normal[2])))
    xaxis = api.relative(paper["rotation"], xaxis_world)
    yaw = api.atan2(xaxis[1], xaxis[0])
    v = api.relative(paper["rotation"], [face_velocity[i] - paper["velocity"][i] for i in range(3)])
    force = item.get("support_contact_n", {}).get(paper_id, 0.0)
    data = dict(
        face_center_paper_m=center,
        footprint_paper_xy_m=paper_points,
        print_frame_local=frame,
        face_height_m=center[2] - 0.005,
        footprint_inside_paper=on_paper,
        footprint_inside_target=min(margins) >= 0,
        minimum_target_margin_m=min(margins),
        tilt_rad=tilt,
        yaw_rad=yaw,
        yaw_error_rad=abs(api.wrap(yaw - target["yaw_rad"])),
        relative_xy_speed_m_s=api.sqrt(v[0] ** 2 + v[1] ** 2),
        paper_contact_n=force,
        print_contact_colliders=contact_names,
        print_face_contact=bool(contact_names),
    )
    data["physical_press"] = bool(
        contact_names and force > 0.02 and -0.002 <= data["face_height_m"] <= 0.003
    )
    data["center_error_m"] = api.hypot(
        *(data["face_center_paper_m"][i] - target["xy_m"][i] for i in (0, 1))
    )
    return data
