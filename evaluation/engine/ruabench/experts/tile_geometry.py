"""Measured table landing selection for a pair of physical quarter turns."""

from math import dist

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from ruabench.env.planner.kinematics.panda_geometry import box_gaps as box_gaps
from ruabench.env.planner.kinematics.panda_geometry import collider_boxes as collider_boxes
from ruabench.env.planner.kinematics.panda_geometry import rotation as rotation
from ruabench.env.planner.kinematics.panda_geometry import solve as solve
from ruabench.env.planner.kinematics.panda_geometry import sphere_gaps as sphere_gaps


def turn_posture(
    model,
    base,
    tool,
    hand,
    pickup,
    xy,
    half,
    anchor_z,
    floor,
    opened,
    grip,
    place,
    starts,
    check_cover,
    initial_rotation,
    *,
    direct_outward=False,
):
    """Find an empty-hand approach connected to both the elevated turn and its setdown."""
    offset = np.array([abs(grip["grasp_tool_offset_m"][0]), 0.0, anchor_z])
    held_width = 2 * half[1]
    grasp = pickup + offset
    approach = grasp.copy()
    approach[2] = pickup[2] + grip["approach_clearance_m"]
    lift = grasp.copy()
    lift[2] = grip["transport_height_m"]

    def load(finger, turn):
        return (finger - turn @ offset, turn @ initial_rotation, half)

    poses = [
        (approach, hand, opened, None, False),
        (grasp, hand, opened, None, False),
        (lift, hand, held_width, load(lift, np.eye(3)), False),
    ]
    if direct_outward:
        # Translate the held tile at lift height before starting the wrist turn.
        end = np.r_[xy + offset[:2], lift[2]]
        for point in np.linspace(lift, end, max(2, 1 + int(np.ceil(dist(lift, end) / 0.025))))[1:]:
            poses.append((point, hand, held_width, load(point, np.eye(3)), False))
    angle = 0.0
    while angle < np.pi / 2:
        angle = min(np.pi / 2, angle + 0.6 * place["held_orientation_path_tolerance_rad"])
        turn = Rot.from_euler("y", -angle).as_matrix()
        finger = np.r_[xy + (turn @ offset)[:2], place["transport_height_m"]]
        poses.append((finger, turn @ hand, held_width, load(finger, turn), False))
    land = np.r_[xy, floor + place["placement_root_height_m"] + place["placement_clearance_m"]]
    finger = land + turn @ offset
    entry = finger + [0, 0, place["placement_entry_clearance_m"]]
    retreat = finger.copy()
    retreat[2] = place["retreat_height_m"]
    poses.extend(
        [
            (entry, turn @ hand, held_width, load(entry, turn), False),
            (finger, turn @ hand, held_width, load(finger, turn), True),
            (retreat, turn @ hand, opened, None, False),
        ]
    )
    # The CPU preview selects a posture. All actual moves still go through native planning.
    for initial in starts:
        q = initial
        margin = np.inf
        jump = 0.0
        for i, (point, orient, width, cargo, supported) in enumerate(poses):
            prev = q
            q, error, angle_error = solve(model, base, tool, point, orient, prev, nearby=True)
            if error > 0.002 or angle_error > 0.015:
                break
            if i == 1:
                grasp_q = q.tolist()
            headroom = float(np.minimum(model.hi - q, q - model.lo).min())
            if headroom < 0.08 or not check_cover(q, width, cargo, supported):
                break
            margin = min(margin, headroom)
            if i == 0:
                approach_q = q.tolist()
            else:
                step = float(np.abs(q - prev).max())
                jump = max(jump, step)
                if step > 1.2:
                    break
        else:
            return dict(
                approach_q=approach_q,
                grasp_q=grasp_q,
                min_joint_margin_rad=margin,
                max_sample_delta_rad=jump,
                samples=len(poses),
            )
    return None


class FlipGeometry:
    def __init__(self, fixed, carrier_boxes, bases):
        from ruabench.env.planner.kinematics import panda_collision as panda

        self.model = panda
        self.bases = bases
        self.fixed = fixed
        self.carrier_boxes = np.array(carrier_boxes)
        labels = panda.labels
        ignore = panda.model["self_collision_ignore"]
        self.self_pairs = np.where(
            np.triu(
                [
                    [
                        a != b and b not in ignore.get(a, ()) and a not in ignore.get(b, ())
                        for b in labels
                    ]
                    for a in labels
                ],
                1,
            )
        )

    def set_flat_geometry(self, mesh_file, pose, covers):
        import trimesh

        mesh = trimesh.load_mesh(mesh_file, process=False)
        mesh.vertices = mesh.vertices @ rotation(pose.orientation_wxyz).T + pose.position_m
        self.rail = mesh
        self.tile_covers = covers

    def flat_rail_gap(self, name, center, orient):
        cover = np.asarray(self.tile_covers[name])
        centers = cover[:, :3] @ orient.T + center
        _, distances, _ = self.rail.nearest.on_surface(centers)
        # A center crossing a thin rail is unsafe even if far from its exit surface.
        inside = self.rail.contains(centers)
        return float(np.min(np.where(inside, -distances, distances) - cover[:, 3]))

    def collision_context(self, state, arm, name, reservations):
        model = self.model
        bodies = state["entities"]
        robot = state["robots"][arm]
        peer = next(r for r in self.bases if r != arm)
        other = state["robots"][peer]
        peer_spheres = model.cover(
            model.transforms(other["joint_pos"][:7], self.bases[peer], other["finger_gap"])
        )
        base = self.bases[arm]
        table = bodies["table_support"]
        floor = table["floor_z"]
        half = np.array(bodies[name]["half_size"])
        tool_offset = rotation(robot["hand_quaternion"]).T @ np.subtract(
            robot["finger_mid_position"], robot["hand_position"]
        )
        others = {}
        for key, body in bodies.items():
            if key != name and body.get("role") == "movable":
                extent = np.abs(np.array(body["rotation"])) @ np.array(body["half_size"])
                others[key] = np.array(body["position"]) + np.array([-extent, extent])
        for key, xy in reservations.items():
            others["reserved_" + key] = np.array([*xy, floor + half[2]]) + np.array([-half, half])
        carrier = bodies["carrier0"]
        c, r = np.array(carrier["position"]), np.array(carrier["rotation"])
        centers = self.carrier_boxes.mean(axis=1) @ r.T + c
        extents = (self.carrier_boxes[:, 1] - self.carrier_boxes[:, 0]) @ np.abs(r).T / 2
        dynamic = dict(
            others,
            **{f"tray_{i}": [p - h, p + h] for i, (p, h) in enumerate(zip(centers, extents))},
        )
        boxes = {
            k: np.array(v)
            for k, v in {**self.fixed, **dynamic}.items()
            if np.all(np.array(v)[1] >= base[:3, 3] - 1.1)
            and np.all(np.array(v)[0] <= base[:3, 3] + 1.1)
        }
        bounds = np.array(list(boxes.values()))
        mount = "RobotAPedestal" if arm == "panda" else "RobotBPedestal"
        exempt = (model.labels == "panda_link0")[:, None] & np.array([mount in k for k in boxes])[
            None, :
        ]
        joint = np.array(robot["joint_pos"][:7])
        starts = [joint, model.home] + [
            np.array([a, 0.35, b, -2.1, 0, 2.0, d])
            for a in (-1.6, 0, 1.6)
            for b in (-1.4, 1.4)
            for d in (-1.8, 1.8)
        ]
        supports = np.array(
            [k.endswith(("/TableSupport", "/table_slab/root/slab_collision")) for k in boxes]
        )
        outside_fingers = ~np.isin(model.labels, ["panda_leftfinger", "panda_rightfinger"])

        def clear(q, width, cargo, supported):
            s = model.cover(model.transforms(q, base, width))
            fixture = box_gaps(s, bounds)
            fixture[exempt] = np.inf
            a, b = self.self_pairs
            self_gap = np.linalg.norm(s[a, :3] - s[b, :3], axis=1) - s[a, 3] - s[b, 3]
            if min(fixture.min(), self_gap.min(), sphere_gaps(s, peer_spheres).min()) < 0:
                return False
            if cargo is None:
                return True
            center, orient, size = cargo
            extents = np.abs(orient) @ size
            obstacles = bounds[~supports] if supported else bounds
            if np.any(
                np.all(
                    (center + extents >= obstacles[:, 0]) & (center - extents <= obstacles[:, 1]),
                    axis=1,
                )
            ):
                return False
            # Only the grasping fingers are intended to touch this tile.
            covers = np.vstack((s[outside_fingers], peer_spheres))
            local = covers.copy()
            local[:, :3] = (covers[:, :3] - center) @ orient
            return box_gaps(local, np.array([[-size, size]])).min() >= 0

        return boxes, others, clear, starts, tool_offset

    def choose(self, state, arm, name, reservations, skills, *, lateral=False, outer_tile=None):
        model = self.model
        base = self.bases[arm]
        bodies = state["entities"]
        robot = state["robots"][arm]
        table = bodies["table_support"]
        floor = table["floor_z"]
        half = np.array(bodies[name]["half_size"])
        source = np.array(bodies[name]["position"])
        anchor_z = bodies[name].get("grasp_offset_m", 0.035)
        boxes, others, clear, starts, tool_offset = self.collision_context(
            state, arm, name, reservations
        )
        # Same two 90-degree turns as the source. Try the measured pickup XY
        # first, then nearby free table columns. Each arm reserves its landing.
        side = 1 if base[1, 3] > source[1] else -1
        offsets = [
            (0, 0),
            (0.055, 0),
            (0, 0.065 * side),
            (0.055, 0.065 * side),
            (0, -0.065 * side),
            (0.055, -0.065 * side),
            (0.11, 0),
            (0, 0.13 * side),
            (0, 0.25 * side),
        ]
        if lateral:
            span = 2 * max(half[:2])
            offsets = [
                (dx, side * dy)
                for dy in (2 * span, 1.5 * span, 2.5 * span, span)
                for dx in (0, span, -span, 2 * span)
            ] + offsets
        outer_limit = None
        if outer_tile is not None:
            prior = bodies[outer_tile]
            prior_extent = abs(np.asarray(prior["rotation"])[1]) @ np.asarray(prior["half_size"])
            outer_edge = side * prior["position"][1] + prior_extent
            # Leave an entire rotating tile envelope and the coordination margin outside it.
            outer_limit = float(outer_edge + np.linalg.norm(half) + 0.040)
            offsets = [
                (prior["position"][0] - source[0] + dx, side * (outer_limit + extra) - source[1])
                for extra in (0.0, half[1], 2 * half[1])
                for dx in (0.0, -2 * half[0], 2 * half[0], -4 * half[0], 4 * half[0])
            ]
        for dx, dy in offsets:
            xy = source[:2] + [dx, dy]
            if np.any(
                np.abs(xy - np.array(table["position"][:2])) + max(half[:2]) + 0.01
                > table["half_size"][:2]
            ):
                continue
            if any(
                dist(xy, box.mean(axis=0)[:2]) < max(half[:2]) * 2 + 0.025
                for box in others.values()
            ):
                continue
            for yaw in (int(side > 0), int(side < 0)):
                hand = Rot.from_euler("y" if yaw else "x", 180, degrees=True).as_matrix()
                edge = np.r_[xy, floor + half[0]]
                flat = np.r_[xy, floor + half[2]]
                checks = []
                # The carried tile is outside its intended table support contacts.
                for center, size in [(edge, half[[2, 1, 0]]), (flat + [0, 0, 0.015], half)]:
                    checks.append(
                        all(
                            np.any((center + size < b[0]) | (center - size > b[1]))
                            for k, b in boxes.items()
                            if not k.endswith(("/TableSupport", "/table_slab/root/slab_collision"))
                        )
                    )
                if not all(checks):
                    continue
                postures = []
                edge_orientation = Rot.from_euler("y", 90, degrees=True).as_matrix()
                orientations = (np.array(bodies[name]["rotation"]), edge_orientation)
                for pickup, orient, grip, place in zip(
                    (source, edge), orientations, skills[::2], skills[1::2]
                ):
                    posture = turn_posture(
                        model,
                        base,
                        tool_offset,
                        hand,
                        pickup,
                        xy,
                        half,
                        anchor_z,
                        floor,
                        robot["gripper_max_width_m"],
                        grip,
                        place,
                        starts,
                        clear,
                        orient,
                        direct_outward=outer_tile is not None,
                    )
                    if posture is None:
                        break
                    postures.append(posture)
                if len(postures) == 2:
                    result = dict(xy=xy.tolist(), yaw=yaw, checks=checks, turns=postures)
                    if outer_tile is not None:
                        result.update(
                            outer_tile=outer_tile,
                            outer_edge=float(outer_edge),
                            outer_limit=outer_limit,
                            outer_sign=side,
                        )
                    return result
        return None

    def alternate_flat_yaw(self, state, arm, name, reservations, landing, goal, settings):
        from dataclasses import replace

        robot = state["robots"][arm]
        body = state["entities"][name]
        hand = rotation(robot["hand_quaternion"])
        finger = np.asarray(robot["finger_mid_position"])
        for degrees in (30, -30, 60, -60, 90, -90):
            final = Rot.from_euler("z", degrees, degrees=True)
            vec = Rot.from_matrix(final.as_matrix() @ np.asarray(body["rotation"]).T).as_rotvec()
            step = Rot.from_rotvec(
                vec
                * min(
                    1.0, 0.6 * goal.orientation_path_tolerance_rad / max(np.linalg.norm(vec), 1e-12)
                )
            ).as_matrix()
            center = np.asarray(landing["xy"]) + (step @ (finger - body["position"]))[:2]
            wrist = np.r_[center, settings.transport_height_m] - step @ (
                finger - robot["hand_position"]
            )
            target = replace(
                goal,
                pose=replace(
                    goal.pose,
                    position_m=wrist.tolist(),
                    orientation_wxyz=np.roll(Rot.from_matrix(step @ hand).as_quat(), 1).tolist(),
                ),
            )
            orient = tuple(np.roll(final.as_quat(), 1).tolist())
            settings_yaw = replace(settings, placement_orientation_wxyz=orient)
            choice = self.review_held_turn(
                state, arm, name, reservations, landing, target, settings_yaw, None
            )
            if choice["after"]:
                choice["flat_yaw_degrees"] = degrees
                return target, settings_yaw, choice
        return None

    def review_held_turn(self, state, arm, name, reservations, landing, goal, place, second_skills):
        """Re-evaluate the pending guarded turn from the measured, loaded arm."""
        robot = state["robots"][arm]
        body = state["entities"][name]
        base = self.bases[arm]
        model = self.model
        table = state["entities"]["table_support"]
        floor = table["floor_z"]
        size = np.array(body["half_size"])
        hand = rotation(robot["hand_quaternion"])
        body_rot = np.array(body["rotation"])
        hand_to_center = hand.T @ (np.array(body["position"]) - robot["hand_position"])
        _, others, clear, starts, tool = self.collision_context(state, arm, name, reservations)
        first_rot = rotation(goal.pose.orientation_wxyz)
        final_body = (
            Rot.from_euler("y", 90, degrees=True).as_matrix()
            if second_skills is not None
            else rotation(getattr(place, "placement_orientation_wxyz", None) or [1, 0, 0, 0])
        )
        body_in_hand = hand.T @ body_rot
        final_hand = final_body @ body_in_hand.T
        if goal.linear_axis == "z":
            final_hand = first_rot
            final_body = final_hand @ body_in_hand
        remaining = Rot.from_matrix(final_hand @ first_rot.T).as_rotvec()
        step_angle = 0.6 * goal.orientation_path_tolerance_rad
        count = int(np.ceil(np.linalg.norm(remaining) / step_angle))
        current_xy = np.array(landing["xy"])
        origin = np.array(landing["original_xy"])
        width = robot["finger_gap"]
        q0 = np.array(robot["joint_pos"][:7])
        a, b = self.self_pairs

        flat = second_skills is None

        def forecast(xy, branch=0):
            shift = np.r_[xy - current_xy, 0.0]
            targets = [(np.array(goal.pose.position_m) + shift, first_rot, False)]
            for n in range(1, count + 1):
                orient = Rot.from_rotvec(remaining * n / count).as_matrix() @ first_rot
                finger_offset = orient @ (tool - hand_to_center)
                finger = np.r_[xy + finger_offset[:2], place.transport_height_m]
                targets.append((finger - orient @ tool, orient, False))
            center = np.r_[xy, floor + place.placement_root_height_m + place.placement_clearance_m]
            drop = center - final_hand @ hand_to_center
            settled = (np.r_[xy, floor + (np.abs(final_body) @ size)[2]], final_body, size)
            # Clearance includes native swept-check margin and measured tracking drift.
            rail_min = self.flat_rail_gap(name, settled[0], settled[1])
            if rail_min < 0.015:
                return None
            descent = len(targets)
            start = targets[-1][0]
            for frac in np.linspace(
                0, 1, max(2, int(np.ceil(np.linalg.norm(start - drop) / 0.015)) + 1)
            )[1:]:
                targets.append((start + frac * (drop - start), final_hand, frac == 1.0))
            min_self, min_joint = np.inf, np.inf
            q = q0
            for k, (pos, rot, supported) in enumerate(targets):
                last = q
                guess = q
                if branch and k >= descent:
                    # Bias redundant motion away from the shoulder limit as the load descends.
                    guess = q.copy()
                    guess[1] += branch * 0.22
                    guess[4] += branch * 0.30
                q, error, angle = solve(model, base, np.zeros(3), pos, rot, guess, nearby=True)
                if error > 0.002 or angle > 0.015 or max(abs(q - last)) > 1.2:
                    return None
                for joint_pos in np.linspace(
                    last, q, max(3, 1 + int(np.ceil(np.max(abs(q - last)) / 0.075)))
                )[1:]:
                    links = model.transforms(joint_pos, base, width)
                    pose = links["panda_hand"]
                    cargo = (
                        pose[:3, 3] + pose[:3, :3] @ hand_to_center,
                        pose[:3, :3] @ body_in_hand,
                        size,
                    )
                    rail_min = min(rail_min, self.flat_rail_gap(name, cargo[0], cargo[1]))
                    if rail_min < 0.015:
                        return None
                    if not clear(joint_pos, width, cargo, supported):
                        return None
                    spheres = model.cover(links)
                    gaps = (
                        np.linalg.norm(spheres[a, :3] - spheres[b, :3], axis=1)
                        - spheres[a, 3]
                        - spheres[b, 3]
                    )
                    min_self = min(min_self, float(gaps.min()))
                    min_joint = min(
                        min_joint,
                        float(np.minimum(model.hi - joint_pos, joint_pos - model.lo).min()),
                    )
            opened = robot["gripper_max_width_m"]
            for gap in np.linspace(width, opened, 5):
                if not clear(q, gap, settled, True):
                    return None
            # The tile settles from the release height onto its parallel table support.
            for z in np.linspace(center[2], settled[0][2], 5):
                settling = np.r_[xy, z]
                rail_min = min(rail_min, self.flat_rail_gap(name, settling, final_body))
                if rail_min < 0.015 or not clear(q, opened, (settling, final_body, size), True):
                    return None
            retreat = np.r_[xy, place.retreat_height_m] - final_hand @ tool
            for point in np.linspace(
                drop, retreat, max(2, int(np.ceil(dist(drop, retreat) / 0.015)) + 1)
            )[1:]:
                last = q
                q, error, angle = solve(
                    model, base, np.zeros(3), point, final_hand, last, nearby=True
                )
                if error > 0.002 or angle > 0.015 or max(abs(q - last)) > 1.2:
                    return None
                if not all(
                    clear(sample, opened, settled, True)
                    for sample in np.linspace(
                        last, q, max(3, 1 + int(np.ceil(np.max(abs(q - last)) / 0.075)))
                    )[1:]
                ):
                    return None
            return dict(
                self_gap_m=min_self,
                joint_margin_rad=min_joint,
                rail_gap_m=rail_min,
                release_and_retreat_checked=True,
                descent_samples=len(targets) - descent,
                redundancy_direction=branch,
            )

        def screened(xy):
            if (
                "outer_limit" in landing
                and landing["outer_sign"] * xy[1] < landing["outer_limit"] - 1e-8
            ):
                return None
            record = forecast(xy)
            if record is None and not flat:
                record = forecast(xy, 1) or forecast(xy, -1)
            return record

        original = screened(current_xy)

        def robust(record):
            return (
                record is not None
                and record["self_gap_m"] >= 0.018
                and record["joint_margin_rad"] >= 0.08
            )

        if robust(original) or (goal.linear_axis == "z" and original is not None):
            return dict(xy=current_xy.tolist(), before=original, after=original, choice="retain")
        if flat:
            # Search near the current column in tile-sized increments, away from the rail first.
            forward = base[:2, 0] / np.linalg.norm(base[:2, 0])
            lateral = np.array([-forward[1], forward[0]])
            for dx, dy in ((u, v) for v in (0, -1, 1) for u in (-1, -2, -3, 0, 1, 2)):
                xy = current_xy + size[0] * dx * forward + size[1] * dy * lateral
                if np.any(
                    abs(xy - table["position"][:2]) + max(size[:2]) + 0.01 > table["half_size"][:2]
                ):
                    continue
                if any(
                    dist(xy, box.mean(axis=0)[:2]) < 2 * max(size[:2]) + 0.025
                    for box in others.values()
                ):
                    continue
                scores = screened(xy)
                if robust(scores):
                    return dict(xy=xy.tolist(), before=original, after=scores, choice="flat_column")
            return dict(
                xy=current_xy.tolist(), before=original, after=None, choice="no_clear_column"
            )
        # The prepared landing is the reference. Limit outward travel to the same
        # envelope as the original two-stage landing selector, without accumulating shifts.
        forward = base[:2, 0]
        forward = forward / np.linalg.norm(forward)
        best = None
        lateral = np.array([-forward[1], forward[0]])
        # Try the original fore/aft adjustments first, then adjacent clear columns.
        columns = [(move, 0.0) for move in (0.0275, 0.055, 0.0825, 0.11)]
        columns += [
            (dx, dy)
            for dy in (size[1], -size[1], 2 * size[1], -2 * size[1])
            for dx in (0.0, size[0], -size[0], 2 * size[0])
        ]
        for dx, dy in columns:
            xy = origin + dx * forward + dy * lateral
            if np.linalg.norm(xy - current_xy) < 0.001:
                continue
            if np.any(
                np.abs(xy - table["position"][:2]) + max(size[:2]) + 0.01 > table["half_size"][:2]
            ):
                continue
            if any(
                dist(xy, box.mean(axis=0)[:2]) < 2 * max(size[:2]) + 0.025
                for box in others.values()
            ):
                continue
            scores = screened(xy)
            if scores is None:
                continue
            if original is not None and (
                scores["self_gap_m"] <= original["self_gap_m"] + 0.003
                or scores["joint_margin_rad"] < min(0.08, original["joint_margin_rad"])
            ):
                continue
            if (
                best is not None
                and not robust(scores)
                and scores["self_gap_m"] <= best["after"]["self_gap_m"]
            ):
                continue
            posture = None
            if second_skills is not None:
                grasp, setdown = second_skills
                regrasp = Rot.from_euler(
                    "y" if landing["yaw"] else "x", 180, degrees=True
                ).as_matrix()
                posture = turn_posture(
                    model,
                    base,
                    tool,
                    regrasp,
                    np.r_[xy, floor + size[0]],
                    xy,
                    size,
                    body.get("grasp_offset_m", 0.035),
                    floor,
                    robot["gripper_max_width_m"],
                    grasp,
                    setdown,
                    starts,
                    clear,
                    final_body,
                )
                if posture is None:
                    continue
            best = dict(
                xy=xy.tolist(), before=original, after=scores, choice="outward", regrasp=posture
            )
            if robust(scores):
                break
        if best is not None:
            return best
        return dict(
            xy=current_xy.tolist(),
            before=original,
            after=original,
            choice="retain" if original is not None else "no_clear_column",
        )

    def select_regrasp(self, state, arm, name, reserved, landing, skills, low_q):
        """Select an empty-hand approach by following the second placement backwards."""
        robot = state["robots"][arm]
        tile = state["entities"][name]
        table = state["entities"]["table_support"]
        half = np.asarray(tile["half_size"])
        pickup = np.asarray(tile["position"])
        initial_rotation = np.asarray(tile["rotation"])
        grip, place = skills
        offset = np.array([abs(grip["grasp_tool_offset_m"][0]), 0.0, tile["grasp_offset_m"]])
        base = self.bases[arm]
        _, others, clear, starts, tool = self.collision_context(state, arm, name, reserved)
        if low_q is not None:
            starts.insert(0, np.asarray(low_q))
        turn_vector = Rot.from_matrix(initial_rotation.T).as_rotvec()
        angle = np.linalg.norm(turn_vector)
        step = 0.6 * place["held_orientation_path_tolerance_rad"]
        # Use the same final partial rotation as the source placement skill.
        angles = [min(angle, index * step) for index in range(int(np.ceil(angle / step)) + 1)]
        current_q = np.asarray(robot["joint_pos"][:7])
        width = 2 * half[1]
        opened = robot["gripper_max_width_m"]
        floor = table["floor_z"]
        a, b = self.self_pairs
        result = None
        original_xy = np.asarray(landing["xy"])
        forward = base[:2, 0] / np.linalg.norm(base[:2, 0])
        for advance in (0.0, max(half[:2]) * 2, max(half[:2]) * 4):
            xy = original_xy + advance * forward
            if np.dot(xy - np.asarray(landing["original_xy"]), forward) > 0.110001:
                continue
            if np.any(
                abs(xy - table["position"][:2]) + max(half[:2]) + 0.01 > table["half_size"][:2]
            ):
                continue
            if any(
                dist(xy, box.mean(axis=0)[:2]) < 2 * max(half[:2]) + 0.025
                for box in others.values()
            ):
                continue
            root = np.r_[
                xy, floor + place["placement_root_height_m"] + place["placement_clearance_m"]
            ]
            for yaw in (landing["yaw"], 1 - landing["yaw"]):
                hand = Rot.from_euler("y" if yaw else "x", 180, degrees=True).as_matrix()
                end_hand = initial_rotation.T @ hand
                end_offset = initial_rotation.T @ offset
                deposit = root + end_offset
                high = deposit.copy()
                high[2] = place["transport_height_m"]
                approach = pickup + offset
                approach[2] = pickup[2] + grip["approach_clearance_m"]
                # These are finger targets. IK converts to the hand frame with the measured offset.
                poses = []
                for finger in np.linspace(deposit, high, 8):
                    poses.append((finger, end_hand, width, True))
                for ang in reversed(angles[1:-1]):
                    turn = Rot.from_rotvec(turn_vector * (ang / angle)).as_matrix()
                    finger = np.r_[xy + (turn @ offset)[:2], grip["transport_height_m"]]
                    poses.append((finger, turn @ hand, width, True))
                lifted = pickup + offset
                lifted[2] = grip["transport_height_m"]
                poses.append((lifted, hand, width, True))
                for finger in np.linspace(lifted, pickup + offset, 6)[1:]:
                    poses.append((finger, hand, width, True))
                for finger in np.linspace(pickup + offset, approach, 5):
                    poses.append((finger, hand, opened, False))
                local_center = tool - hand.T @ offset
                local_rotation = hand.T @ initial_rotation
                for seed in starts:
                    q = seed
                    min_joint, min_self, max_delta = np.inf, np.inf, 0.0
                    path = list(enumerate(poses))
                    approach_q = None
                    # Re-solve forward from the selected empty-hand approach as native control will.
                    for count, (index, (finger, rot, gap, held)) in enumerate(path + path[-2::-1]):
                        previous = q
                        q, err, ang = solve(
                            self.model, base, tool, finger, rot, previous, nearby=True
                        )
                        delta = float(np.abs(q - previous).max()) if count else 0.0
                        if err > 0.002 or ang > 0.015 or delta > 1.2:
                            break
                        max_delta = max(max_delta, delta)
                        valid = True
                        for sample in ((previous + q) * 0.5, q) if count else (q,):
                            links = self.model.transforms(sample, base, gap)
                            tcp = links["panda_hand"]
                            center = tcp[:3, 3] + tcp[:3, :3] @ local_center if held else pickup
                            orient = tcp[:3, :3] @ local_rotation if held else initial_rotation
                            may_touch_table = not held or np.linalg.norm(center - pickup) < 0.006
                            if not clear(sample, gap, (center, orient, half), may_touch_table):
                                valid = False
                                break
                            if index < 8 and not clear(
                                sample, opened, (np.r_[xy, floor + half[2]], np.eye(3), half), True
                            ):
                                valid = False
                                break
                            spheres = self.model.cover(links)
                            self_gaps = (
                                np.linalg.norm(spheres[a, :3] - spheres[b, :3], axis=1)
                                - spheres[a, 3]
                                - spheres[b, 3]
                            )
                            min_self = min(min_self, float(self_gaps.min()))
                            min_joint = min(
                                min_joint,
                                float(
                                    np.minimum(self.model.hi - sample, sample - self.model.lo).min()
                                ),
                            )
                        if not valid or min_joint < 0.08 or min_self < 0.008:
                            break
                        if index == len(poses) - 1:
                            approach_q = q.tolist()
                        if index == 0:
                            low = q.tolist()
                        if index == 7:
                            high_q = q.tolist()
                    else:
                        rank = (
                            min(min_joint / 0.35, min_self / 0.04),
                            -advance,
                            -np.linalg.norm(np.asarray(approach_q) - current_q),
                        )
                        if result is None or rank > result[0]:
                            result = (
                                rank,
                                dict(
                                    xy=xy.tolist(),
                                    yaw=yaw,
                                    approach_q=approach_q,
                                    low_q=low,
                                    high_q=high_q,
                                    min_joint_margin_rad=min_joint,
                                    min_self_gap_m=min_self,
                                    max_sample_delta_rad=max_delta,
                                    samples=len(poses),
                                    directions=2,
                                ),
                            )
                        if rank[0] >= 1.0:
                            return result[1]
        return result[1] if result is not None else None
