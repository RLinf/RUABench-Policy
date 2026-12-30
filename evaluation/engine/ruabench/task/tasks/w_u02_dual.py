"""Two interchangeable arms share a conveyor and an ordered bowl stack."""

from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from math import ceil, dist, hypot, pi, sqrt

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import JointGoal
from ruabench.env.planner.kinematics.peer_planning import TimedArms, interp
from ruabench.experts.base import Decision
from ruabench.experts.bowl_dispatch import BowlScheduler
from ruabench.experts.bowl_pickup_window import pickup_window as panda_pickup_window
from ruabench.experts.robot_state import robot_view
from ruabench.task.shared.assembly import touching
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.bowl_cooperation import Cooperation
from ruabench.task.shared.subtask_score import score_details
from ruabench.task.shared.task_families.w_u02.w_u02 import Task as ConveyorBowls

_ARX5_TOOL_QUAT = (sqrt(0.5), 0.0, -sqrt(0.5), 0.0)
_ARX5_TOOL_QUAT_FLIP = (0.0, sqrt(0.5), 0.0, sqrt(0.5))
_ARX5_RIM_CLEARANCE_M = 0.004
_ARX5_MIDDLE_RELEASE_HEIGHT_M = 0.046
_ARX5_MIDDLE_PRELOWER_HEIGHT_M = 0.058


def _is_arx5_robot(robot):
    return robot.get("tool_frame") == "link6"


def _panda_to_link6_quat(quat, *, flip_jaw=False):
    return multiply(tuple(quat), _ARX5_TOOL_QUAT_FLIP if flip_jaw else _ARX5_TOOL_QUAT)


def _panda_to_link6_vec(vec, *, flip_jaw=False):
    if flip_jaw:
        return [float(vec[2]), float(-vec[1]), float(vec[0])]
    return [float(vec[2]), float(vec[1]), float(-vec[0])]


@lru_cache(maxsize=4096)
def _arx5_reachable(hand_xyz, orientation, min_self_clear_m=0.0):
    from ruabench.env.planner.kinematics import arx5_collision as m

    target = np.asarray(hand_xyz, dtype=np.float64)
    rotation = Rotation.from_quat(orientation).as_matrix()
    bounds = (m.lo, m.hi)

    def error(q):
        hand = m.transforms(q, np.eye(4))["link6"]
        angle = Rotation.from_matrix(rotation @ hand[:3, :3].T).as_rotvec()
        return np.r_[hand[:3, 3] - target, 0.24 * angle]

    for initial in (
        np.array([0.0, 1.825, 1.743, -1.489, 0.0, 0.0]),
        np.array([0.5, 1.2, 1.2, -1.0, 0.0, 0.0]),
        np.array([-0.5, 1.2, 1.2, -1.0, 0.0, 0.0]),
        np.array([-2.4, 1.3, 0.95, -1.4, -0.2, -0.9]),
        np.array([2.4, 1.3, 0.95, -1.4, 0.2, 0.9]),
    ):
        q0 = np.clip(initial, m.lo + 1e-4, m.hi - 1e-4)
        sol = least_squares(error, q0, bounds=bounds, max_nfev=85)
        if np.linalg.norm(sol.fun[:3]) < 0.003 and np.linalg.norm(sol.fun[3:]) < 0.005:
            if min_self_clear_m <= 0.0:
                return True
            fk = m.transforms(sol.x, np.eye(4), 0.015)
            clear = True
            for a_name, b_name in (
                ("link1", "link5"),
                ("link1", "link6"),
                ("link2", "link5"),
                ("link2", "link6"),
                ("link3", "link6"),
            ):
                ai, aj = m.spheres.get(a_name), m.spheres.get(b_name)
                if ai is None or aj is None or not len(ai) or not len(aj):
                    continue
                pi = ai[:, :3] @ fk[a_name][:3, :3].T + fk[a_name][:3, 3]
                pj = aj[:, :3] @ fk[b_name][:3, :3].T + fk[b_name][:3, 3]
                if (cdist(pi, pj) - ai[:, 3:4] - aj[:, 3][None, :]).min() < min_self_clear_m:
                    clear = False
                    break
            if clear:
                return True
    return False


def _arx5_pickup_window(state, arm, item, base, settings):
    body = state["entities"][item]
    anchor = np.array(body["grasp_position"], dtype=float)
    pos = body["position"]
    mirrored = (base[0] - pos[0]) * (anchor[0] - pos[0]) < 0
    if mirrored:
        anchor[:2] = 2 * np.asarray(pos[:2]) - anchor[:2]
    if abs(anchor[1] - base[1]) > 0.38:
        return None
    if "grasp_orientation_wxyz" in settings:
        w, x, y, z = settings["grasp_orientation_wxyz"]
        rot = Rotation.from_quat([x, y, z, w])
    else:
        rot = Rotation.from_euler("z", settings["gripper_yaw_rad"]) * Rotation.from_euler("x", pi)
    if mirrored:
        rot = Rotation.from_euler("z", pi) * rot
    finger = anchor + rot.apply(settings.get("grasp_tool_offset_m", (0, 0, 0)))
    finger[2] += settings.get("grasp_clearance_m", 0)
    robot = state["robots"][arm]
    offset = np.linalg.norm(np.subtract(robot["hand_position"], robot["finger_mid_position"]))
    tcp = finger - rot.apply([0, 0, offset]) - np.asarray(base)
    rot_link6 = rot * (
        Rotation.from_euler("z", pi) * Rotation.from_euler("y", -pi / 2)
        if base[1] < 0
        else Rotation.from_euler("y", -pi / 2)
    )
    orientation = tuple(rot_link6.as_quat())
    if not _arx5_reachable(tuple(np.round(tcp, 2)), orientation):
        return None
    for clearance in (0.10, settings["approach_clearance_m"], 0.14):
        hover = tcp.copy()
        hover[2] += clearance + anchor[2] - finger[2]
        if _arx5_reachable(tuple(np.round(hover, 2)), orientation):
            return clearance
    return None


def _arx5_opening_clearance(state, support, release_width):
    from ruabench.env.planner.kinematics import arx5_collision as m

    robot = state["robot"]
    normal = np.asarray(support["rotation"], dtype=np.float64)[:, 2]
    hand_rot = Rotation.from_quat(np.roll(robot["hand_quaternion"], -1)).as_matrix()
    hand_pos = np.asarray(robot["hand_position"], dtype=np.float64)
    support_pos = np.asarray(support["position"], dtype=np.float64)
    rim_z_proj = 2.0 * float(support["half_size"][2])
    min_clear = float("inf")
    for gap in (float(robot["finger_gap"]), float(release_width)):
        fk = m.transforms(np.zeros(m.DOF), np.eye(4), gap)
        inv_l6 = np.linalg.inv(fk["link6"])
        for link_name in ("link7", "link8"):
            ar = m.spheres.get(link_name)
            if ar is None or not len(ar):
                continue
            tf = inv_l6 @ fk[link_name]
            pts_l6 = ar[:, :3] @ tf[:3, :3].T + tf[:3, 3]
            pts_w = pts_l6 @ hand_rot.T + hand_pos
            proj = (pts_w - support_pos) @ normal - ar[:, 3] - rim_z_proj
            min_clear = min(min_clear, float(proj.min()))
    return min_clear


def _high_rim_z(support):
    nx, ny, nz = (row[2] for row in support["rotation"])
    rim_height = 2.0 * support["half_size"][2]
    rim_radius = max(support["half_size"][:2])
    return support["position"][2] + rim_height * nz + rim_radius * hypot(nx, ny)


class DualArmBowlScheduler(BowlScheduler):
    @staticmethod
    def _arm_dof(robot):
        return 6 if _is_arx5_robot(robot) else 7

    def reset(self, state):
        super().reset(state)
        self.park_q = {}
        self._arx5_parks = {}
        self._all_seated_s = None
        for r in state["robots"]:
            rob = state["robots"][r]
            if _is_arx5_robot(rob):
                base = next(e.position for e in self.task.definitions if e.entity_id == r)
                yaw = 1.57 if base[1] > 0 else -1.57
                # Lean link2/link3 outward along +/-Y so the elbow clears the peer arm
                # reaching across to carrier5 by >85 mm (well above the 40 mm peer margin).
                self.park_q[r] = (
                    (yaw, 2.80, 2.50, -0.35, 0.0, 0.0)
                    if r == "panda"
                    else (yaw, 2.4, 1.8, -0.3, 0.0, 0.0)
                )
            else:
                self.park_q[r] = tuple(float(q) for q in rob["joint_pos"][:7])

    def _available_arx5(self, state):
        stable = [self.task.seated_now(state, i) for i in range(3)]
        busy = {job["bowl"] for job in self.jobs.values()}
        for i in range(3):
            name = f"part{i}"
            owner = self.owners[name]
            if stable[i] or name in busy or grasping_arm_ids(state["entities"][name]):
                continue
            on_belt = touching(state, self.task.paths[name], self.task.paths["conveyor"])
            staged = self.task.staged_now(state, name)
            if not on_belt and not staged:
                continue
            if staged:
                if not all(stable[:i]):
                    continue
                if i > 0 and owner != self.owners[f"part{i - 1}"]:
                    peer = next(r for r in state["robots"] if r != owner)
                    transfer = self.withdrawals.setdefault(
                        peer, dict(incoming=owner, bowl=name, sent=False, staged=True)
                    )
                    if not transfer.get("clear"):
                        continue
                    del self.withdrawals[peer]
                yield name, owner, True, "table_support"
                continue
            if i == 1 and owner == self.owners["part0"] and not stable[0]:
                continue
            if self.serial and not all(stable[:i]):
                continue
            if self.small_between and i == 2 and not stable[1]:
                medium = self.jobs.get(self.owners["part1"], {})
                if (
                    not stable[0]
                    or medium.get("bowl") != "part1"
                    or medium.get("target") != "carrier5"
                ):
                    continue
            direct = i == 0 or (all(stable[:i]) and owner == self.owners[f"part{i - 1}"])
            yield name, owner, direct, "conveyor"

    def _hold_point(self, state, arm, name):
        if not _is_arx5_robot(state["robots"][arm]):
            return super()._hold_point(state, arm, name)
        shapes = self.task.staging_geometry()
        base = next(e.position for e in self.task.definitions if e.entity_id == arm)
        hand = state["robots"][arm]["hand_position"][:2]
        obj = state["entities"][name]["position"][:2]
        other_hands = [r["hand_position"][:2] for k, r in state["robots"].items() if k != arm]
        occupied = [
            (body["position"][:2], max(body["half_size"][:2]))
            for k, body in state["entities"].items()
            if k != name
            and body.get("half_size")
            and k not in ("table_support", "conveyor", "carrier5")
        ]
        occupied.extend(
            (e.position[:2], 0.055)
            for e in self.task.definitions
            if e.role == "robot" and e.entity_id != arm
        )
        occupied.extend(
            (j["stage_xy"], shapes[j["bowl"]]) for j in self.jobs.values() if j.get("stage_xy")
        )
        carrier_y = float(state["entities"]["carrier5"]["position"][1])
        grasp = self._nesting_grasp()
        q_orig = grasp["settings"]["grasp_orientation_wxyz"]
        q_l6 = _panda_to_link6_quat(q_orig, flip_jaw=base[1] < 0)
        q_xyzw = (q_l6[1], q_l6[2], q_l6[3], q_l6[0])
        x0, x1, y0, y1 = self.task.stage_bounds(state, "table_support")
        options = []
        for ix in range(ceil((x1 - x0) / 0.02)):
            for iy in range(ceil((y1 - y0) / 0.02)):
                xy = (x0 + (ix + 0.5) * 0.02, y0 + (iy + 0.5) * 0.02)
                if not self.task.staging_fits(state, name, xy, margin=0.005):
                    continue
                reach = dist(base[:2], xy)
                if reach > 0.54 or any(dist(xy, p) < shapes[name] + r + 0.04 for p, r in occupied):
                    continue
                peer_clearance = min(dist(xy, p) for p in other_hands)
                if peer_clearance < 0.25:
                    continue
                # Stage clear of fixture:conveyor (min_x=-0.076) and carrier5 so the arm can
                # release cleanly on table_support and park out of the peer arm's corridor.
                carrier_y_gap = abs(xy[1] - carrier_y)
                if xy[0] > -0.16 or xy[0] < -0.22 or carrier_y_gap < 0.14:
                    continue
                if (xy[1] - carrier_y) * (1.0 if base[1] > 0 else -1.0) <= 0:
                    continue
                rel_tr = (xy[0] - 0.098 - base[0], xy[1] - base[1], 1.071 - base[2])
                rel_rel = (xy[0] - 0.098 - base[0], xy[1] - base[1], 0.967 - base[2])
                if not (
                    _arx5_reachable(tuple(np.round(rel_tr, 2)), q_xyzw, min_self_clear_m=0.015)
                    and _arx5_reachable(tuple(np.round(rel_rel, 2)), q_xyzw, min_self_clear_m=0.015)
                ):
                    continue
                cost = (
                    dist(xy, obj)
                    + 0.35 * dist(xy, hand)
                    + 1.0 * abs(xy[0] + 0.18)
                    - 2.0 * min(carrier_y_gap, 0.20)
                    - 0.25 * min(peer_clearance, 0.50)
                )
                options.append((cost, xy))
        return min(options)[1] if options else None

    def _assign(
        self, state, arm, name, source, nest, stage_xy, approach_clearance=None, held_job=None
    ):
        super()._assign(state, arm, name, source, nest, stage_xy, approach_clearance, held_job)
        if not _is_arx5_robot(state["robots"][arm]):
            return
        if not nest:
            self.jobs[arm]["target"] = "table_support"
        base = next(e.position for e in self.task.definitions if e.entity_id == arm)
        flip_jaw = base[1] < 0
        child = self.parallel_branches[arm]
        grasp_step_cfg = next(s["settings"] for s in child.steps if s.get("skill") == "grasp")
        grasp_ori_panda = list(grasp_step_cfg["grasp_orientation_wxyz"])
        grasp_off_panda = list(grasp_step_cfg["grasp_tool_offset_m"])
        for step in child.steps:
            settings = step.get("settings")
            if not settings:
                continue
            settings["follow_object_yaw"] = False
            if "transport_height_m" in settings and settings["transport_height_m"] is not None:
                cap_z = 1.04 if (nest and name == "part2") else 0.99
                settings["transport_height_m"] = min(float(settings["transport_height_m"]), cap_z)
            if "retreat_height_m" in settings and settings["retreat_height_m"] is not None:
                settings["retreat_height_m"] = min(float(settings["retreat_height_m"]), 0.99)
            settings["lifted_height_m"] = min(float(settings.get("lifted_height_m", 0.91)), 0.87)
            if step.get("skill") == "grasp":
                settings["pre_grasp_width_m"] = 0.046
                settings["approach_clearance_m"] = min(
                    float(settings.get("approach_clearance_m", 0.10)), 0.10
                )
                settings["pickup_prediction_limit_s"] = 1.0
            if step.get("skill") == "place":
                # ARX5 link6 -Z points sideways (+Y/-Y) instead of up; always withdraw along world +Z.
                settings["release_retract_world_z"] = True
                settings["retreat_keep_orientation"] = True
                if nest:
                    # An opened jaw can retain one finger contact after the bowl
                    # takes its weight on the support. Retract at the measured gap.
                    settings["withdraw_on_support"] = True
                    if name in ("part1", "part2"):
                        step["target_id"] = f"part{int(name[4:]) - 1}"
                        settings["release_on_support"] = False
                        settings["stop_on_support"] = False
                        settings["release_width_m"] = 0.032
                        settings["release_retract_m"] = 0.025
                        settings["finish_on_withdrawal"] = True
                        settings["support_tilt_tolerance_rad"] = 0.25
                        settings["placement_tolerance_m"] = 0.004
                        # Reduce loaded tracking error against the measured peer-clearance guard.
                        settings["held_time_scale"] = 1.35
                        settings["held_settle_error_rad"] = 0.008
                        object_settings = step.setdefault("settings_by_object", {}).setdefault(
                            name, {}
                        )
                        if name == "part1":
                            settings["release_duration_s"] = 0.35
                            settings["placement_prelower_linear_z"] = True
                            # Keep the nominal prelower height while shortening the descent.
                            object_settings["placement_entry_clearance_m"] = (
                                _ARX5_MIDDLE_PRELOWER_HEIGHT_M - _ARX5_MIDDLE_RELEASE_HEIGHT_M
                            )
                        else:
                            settings["monitor_held_object"] = False
                            settings["descent_linear_axis"] = "z"
                            settings["transfer_alignment_tolerance_m"] = 0.004
                            object_settings["release_width_m"] = 0.056
                            object_settings["release_duration_s"] = 0.08
            if not nest and step.get("skill") == "place":
                settings["grasp_clearance_m"] = 0.0
                settings["hold_grasp_orientation"] = True
                settings["keep_object_upright"] = False
                settings["release_on_support"] = False
                settings["stop_on_support"] = False
                settings["placement_clearance_m"] = 0.002
                settings["release_width_m"] = 0.050
                settings["release_retract_m"] = 0.06
                settings["placement_tolerance_m"] = 0.015
                settings["require_precise_placement"] = False
                settings["release_duration_s"] = 0.5
                settings["grasp_orientation_wxyz"] = list(grasp_ori_panda)
                settings["grasp_tool_offset_m"] = list(grasp_off_panda)
            if (
                "grasp_orientation_wxyz" in settings
                and settings["grasp_orientation_wxyz"] is not None
            ):
                settings["grasp_orientation_wxyz"] = list(
                    _panda_to_link6_quat(settings["grasp_orientation_wxyz"], flip_jaw=flip_jaw)
                )
            if "grasp_tool_offset_m" in settings and settings["grasp_tool_offset_m"] is not None:
                settings["grasp_tool_offset_m"] = _panda_to_link6_vec(
                    settings["grasp_tool_offset_m"], flip_jaw=flip_jaw
                )
            if "settings_by_object" in step:
                sbo = deepcopy(step["settings_by_object"])
                for obj_cfg in sbo.values():
                    if obj_cfg.get("grasp_tool_offset_m") is not None:
                        obj_cfg["grasp_tool_offset_m"] = _panda_to_link6_vec(
                            obj_cfg["grasp_tool_offset_m"], flip_jaw=flip_jaw
                        )
                step["settings_by_object"] = sbo

    def _receiver_gaps(self, state, outgoing, incoming, bowl):
        def envelope(r):
            model = next(e for e in self.task.definitions if e.entity_id == r)
            base = np.eye(4)
            base[:3, 3] = model.position
            rob = state["robots"][r]
            if _is_arx5_robot(rob):
                from ruabench.env.planner.kinematics import arx5_collision as m

                spheres = m.cover(m.transforms(rob["joint_pos"][:6], base, rob["finger_gap"]))
                spheres[m.FINGER_MASK, 3] += 0.04
                return spheres
            from ruabench.env.planner.kinematics.panda_collision import cover, labels, transforms

            spheres = cover(transforms(rob["joint_pos"][:7], base, rob["finger_gap"]))
            spheres[np.char.find(labels.astype(str), "finger") >= 0, 3] += 0.04
            return spheres

        peer, holder = envelope(outgoing), envelope(incoming)
        arm_gap = np.min(cdist(peer[:, :3], holder[:, :3]) - peer[:, 3, None] - holder[:, 3])
        item = state["entities"][bowl]
        start = np.asarray(item["position"])
        support_id = "carrier5"
        if _is_arx5_robot(state["robots"][incoming]) and bowl != "part0":
            support_id = f"part{int(bowl[4:]) - 1}"
        end = np.array(state["entities"][support_id]["position"])
        end[2] = max(end[2], start[2])
        radius = np.linalg.norm(np.asarray(item["half_size"]) * [1, 1, 2])
        axis = end - start
        fraction = np.clip(((peer[:, :3] - start) @ axis) / max(axis @ axis, 1e-12), 0, 1)
        cargo_gap = np.min(
            np.linalg.norm(peer[:, :3] - start - fraction[:, None] * axis, axis=1)
            - peer[:, 3]
            - radius
        )
        return float(arm_gap), float(cargo_gap)

    def _withdraw(self, state, arm, transition, feedback):
        incoming = transition["incoming"]
        name = transition["bowl"]
        if transition.get("staged"):
            if self.task.seated_now(state, int(name[4:])) or (
                not self.task.staged_now(state, name)
                and (incoming not in self.jobs or self.jobs[incoming]["bowl"] != name)
            ):
                del self.withdrawals[arm]
                return Decision()
        elif incoming not in self.jobs or self.jobs[incoming]["bowl"] != name:
            del self.withdrawals[arm]
            return Decision()
        if arm in self.jobs or any(arm in grasping_arm_ids(b) for b in state["entities"].values()):
            return None
        rob = state["robots"][arm]
        dof = self._arm_dof(rob)
        q = self.park_q[arm]
        if name == "part2" and arm == "panda" and _is_arx5_robot(rob):
            # Keep the forearm farther out in -Y through the final placement and retreat.
            q = (q[0], 2.80, 2.50, -0.35, 0.0, 0.0)
        if max(abs(a - b) for a, b in zip(rob["joint_pos"][:dof], q)) > 0.025:
            if not transition["sent"]:
                transition["sent"] = True
                self.history.append(dict(event="withdraw", arm=arm, t=state["sim_time_s"]))
                return Decision("submit", goal=JointGoal(arm, tuple(rob["joint_names"][:dof]), q))
            return Decision()
        if transition["sent"] and feedback.status != "succeeded":
            return Decision()
        if not transition.get("clear"):
            gaps = self._receiver_gaps(state, arm, incoming, name)
            if min(gaps) > 0.04:
                transition["clear"] = True
                if incoming in self.jobs:
                    self.jobs[incoming]["handoff_gaps_m"] = gaps
                self.history.append(
                    dict(event="receiver_clear", arm=arm, gaps_m=gaps, t=state["sim_time_s"])
                )
        return Decision()

    def _park_staged_arm(self, state, arm, feedback):
        rec = self._arx5_parks[arm]
        rob = state["robots"][arm]
        q = self.park_q[arm]
        if max(abs(a - b) for a, b in zip(rob["joint_pos"][:6], q)) <= 0.025:
            if not rec["sent"] or feedback.status == "succeeded":
                del self._arx5_parks[arm]
            return Decision()
        if not rec["sent"]:
            rec["sent"] = True
            return Decision("submit", goal=JointGoal(arm, tuple(rob["joint_names"][:6]), q))
        if feedback.status == "failed":
            del self._arx5_parks[arm]
        return Decision()

    def step(self, state, feedback, *, robot_feedback=None, blocked_robot_ids=()):
        arx5_cell = all(_is_arx5_robot(r) for r in state["robots"].values())
        free = [
            r
            for r in self.priority
            if r not in self.jobs
            and r not in self.withdrawals
            and r not in self._arx5_parks
            and r not in blocked_robot_ids
        ]
        avail = (
            self._available_arx5(state)
            if arx5_cell
            else ((n, a, nest, "conveyor") for n, a, nest in self._available(state))
        )
        for name, arm, nest, source in avail:
            if arm not in free or (self.serial and self.jobs):
                continue
            base = next(e.position for e in self.task.definitions if e.entity_id == arm)
            grasp = self._nesting_grasp()
            settings = {**grasp["settings"], **grasp.get("settings_by_object", {}).get(name, {})}
            if _is_arx5_robot(state["robots"][arm]):
                clearance = _arx5_pickup_window(state, arm, name, base, settings)
            else:
                clearance = panda_pickup_window(state, arm, name, base, settings)
            if not clearance:
                continue
            xy = None if nest else self._hold_point(state, arm, name)
            if nest or xy is not None:
                self._assign(state, arm, name, source, nest, xy, clearance)
                free.remove(arm)
        decisions = {}
        for arm, child in list(self.parallel_branches.items()):
            if arm in blocked_robot_ids:
                continue
            if not _is_arx5_robot(state["robots"][arm]):
                route = self._held_route(state, arm, child)
                if route is not None:
                    decisions[arm] = route
                    continue
            decision = child.step(robot_view(state, arm), robot_feedback[arm])
            if (
                not _is_arx5_robot(state["robots"][arm])
                and self.jobs[arm]["target"] == "hold_above_table"
                and getattr(child.active, "phase", None) == "lower"
            ):
                decision = Decision()
            if child.failure or decision.status == "failed":
                self.failure = f"{arm}/{self.jobs[arm]['bowl']}/{child.phase}: {child.failure or decision.reason}"
            if decision.action == "finish" and decision.status == "succeeded":
                finished_job = self.jobs.pop(arm)
                self.history.append(dict(finished_job, event="finished", end_s=state["sim_time_s"]))
                del self.parallel_branches[arm]
                if (
                    _is_arx5_robot(state["robots"][arm])
                    and finished_job["target"] == "table_support"
                ):
                    self._arx5_parks[arm] = dict(sent=False)
                decision = Decision()
            decisions[arm] = decision
        for arm in list(self._arx5_parks):
            if (
                arm not in blocked_robot_ids
                and arm not in self.jobs
                and arm not in self.withdrawals
            ):
                decisions[arm] = self._park_staged_arm(state, arm, robot_feedback[arm])
        for arm, transition in list(self.withdrawals.items()):
            if arm not in blocked_robot_ids and arm not in self.jobs:
                retreat = self._withdraw(state, arm, transition, robot_feedback[arm])
                if retreat is not None:
                    decisions[arm] = retreat
        self.phase = (
            " | ".join(
                f"{r} {self.jobs[r]['bowl']} {s.phase}" for r, s in self.parallel_branches.items()
            )
            or "waiting_for_feed"
        )
        if (
            arx5_cell
            and not self.failure
            and not self.jobs
            and all(self.task.seated_now(state, i) for i in range(3))
        ):
            if self._all_seated_s is None:
                self._all_seated_s = state["sim_time_s"]
            elif state["sim_time_s"] - self._all_seated_s >= 0.6:
                return Decision("finish", status="succeeded")
        else:
            self._all_seated_s = None
        return Decision(
            "parallel",
            arms=decisions,
            status="failed" if self.failure else "running",
            reason=self.failure,
        )


class _SafeTimedArms(TimedArms):
    """TimedArms subclass supporting 6-DoF ARX5 concurrent motion checks."""

    def clear(self, paths, cargo, end=None):
        times = np.unique(np.concatenate([p[0] for p in paths]))
        if end is not None:
            times = np.unique(np.append(times[times < end], end))
        t_len = len(times)
        if t_len == 0:
            return True, 99.0, None
        rid0, rid1 = self.arm_ids[0], self.arm_ids[1]
        stat0 = len(paths[0][0]) == 1
        stat1 = len(paths[1][0]) == 1
        q0 = np.repeat(paths[0][1][:1], t_len, axis=0) if stat0 else interp(paths[0], times)
        q1 = np.repeat(paths[1][1][:1], t_len, axis=0) if stat1 else interp(paths[1], times)

        if end is None and (stat0 ^ stat1) and t_len > 2:
            return super().clear(paths, cargo, end=None)

        dof0 = q0.shape[1]
        dof1 = q1.shape[1]
        dq0 = (
            np.zeros_like(q0)
            if stat0 or t_len == 1
            else np.vstack((q0[1:] - q0[:-1], np.zeros((1, dof0), dtype=np.float64)))
        )
        dq1 = (
            np.zeros_like(q1)
            if stat1 or t_len == 1
            else np.vstack((q1[1:] - q1[:-1], np.zeros((1, dof1), dtype=np.float64)))
        )
        bounds = 1.6 * (np.sum(np.abs(dq0), axis=1) + np.sum(np.abs(dq1), axis=1))
        subs = np.maximum(1, np.ceil(bounds / 0.025).astype(np.int64))
        total = int(subs.sum())
        seg_idx = np.repeat(np.arange(t_len, dtype=np.int64), subs)
        starts = np.cumsum(subs) - subs
        j_idx = np.arange(total, dtype=np.float64) - np.repeat(starts, subs)
        frac = (j_idx / subs[seg_idx])[:, None]
        penalties = bounds[seg_idx] / subs[seg_idx]

        minimum = 99.0
        s0_const = self._spheres_batch(rid0, q0[:1], cargo[0]) if stat0 else None
        s1_const = self._spheres_batch(rid1, q1[:1], cargo[1]) if stat1 else None
        step_block = 192
        for start in range(0, total, step_block):
            stop = min(total, start + step_block)
            sl = slice(start, stop)
            seg_sl = seg_idx[sl]
            frac_sl = frac[sl]
            a_blk = (
                s0_const
                if stat0
                else self._spheres_batch(rid0, q0[seg_sl] + dq0[seg_sl] * frac_sl, cargo[0])
            )
            b_blk = (
                s1_const
                if stat1
                else self._spheres_batch(rid1, q1[seg_sl] + dq1[seg_sl] * frac_sl, cargo[1])
            )
            ok, minimum, hit = self._scan_chunks(
                a_blk, b_blk, penalties[sl], seg_sl, times, minimum
            )
            if not ok:
                return False, minimum, hit
        return True, minimum, None


class DualBowlTask(ConveyorBowls):
    clamp_receiver_clearance = True
    peer_motion_guard = _SafeTimedArms
    measure_arm_contacts = True
    max_foot_height_m = 0.052
    max_settle_drift_m = 0.012
    task_id = "W-U02-DUAL"
    instruction = (
        "Use both arms to collect arriving bowls. Place an eligible bowl directly in the "
        "receiver; temporarily stage a bowl on the table when its support is not ready. "
        "Nest the three bowls largest to smallest from bottom to top. Ignore distractors."
    )

    def validate_config(self):
        super().validate_config()
        robots = [e for e in self.definitions if e.role == "robot"]
        if {e.entity_id for e in robots} != {"panda", "panda_b"} or len(robots) != 2:
            raise ValueError("the conveyor workcell needs two distinct Pandas")
        if len({e.prim_path for e in robots}) != 2:
            raise ValueError("the two robots must have distinct contact roots")

    def placement_good(self, state, i, j):
        name = f"part{i}"
        entity = state["entities"][name]
        if entity.get("grasped") or grasping_arm_ids(entity):
            return False
        if any(
            touching(state, self.paths[name], arm.prim_path)
            for arm in self.definitions
            if arm.role == "robot"
        ):
            return False
        return super().placement_good(state, i, j)

    expert_sequence = DualArmBowlScheduler
    expert_failure_is_task_failure = False

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.audit = Cooperation()
        self._table_contact_since = {}

    def scene_spec(self):
        scene = super().scene_spec()
        feed_props = {
            prop["entity_id"]
            for prop in scene.sampled.get("background_clutter", {}).get("objects", ())
            if prop["support"] == "conveyor"
        }
        entities = []
        for entity in scene.entities:
            if entity.entity_id in feed_props:
                # The slow belt cannot wake a sleeping prop through surface velocity.
                entity = replace(entity, parameters={**entity.parameters, "allow_sleep": False})
            entities.append(entity)
        return replace(scene, entities=tuple(entities))

    def reset(self, context, rng):
        super().reset(context, rng)
        self.audit = Cooperation()
        self._table_contact_since = {}

    def staging_geometry(self):
        if not hasattr(self, "_stage_shapes"):
            shapes = {}
            for e in self.definitions:
                if e.entity_id in ("table_support", "conveyor", "carrier5"):
                    lo, hi = entity_bounds(e)
                    shapes[e.entity_id] = (lo - e.position, hi - e.position)
                elif e.role == "movable":
                    shapes[e.entity_id] = max(e.parameters["half_size"][:2])
            self._stage_shapes = shapes
        return self._stage_shapes

    def stage_bounds(self, state, name):
        lo, hi = self.staging_geometry()[name]
        fixture = state["entities"].get(name)
        p = (
            fixture["position"]
            if fixture is not None
            else next(e.position for e in self.definitions if e.entity_id == name)
        )
        return (lo[0] + p[0], hi[0] + p[0], lo[1] + p[1], hi[1] + p[1])

    def staging_fits(self, state, name, xy, margin=0.0):
        x, y = xy
        radius = self.staging_geometry()[name] + margin
        left, right, front, back = self.stage_bounds(state, "table_support")
        if min(x - left, right - x, y - front, back - y) < radius:
            return False
        for obstacle in ("conveyor", "carrier5"):
            left, right, front, back = self.stage_bounds(state, obstacle)
            if hypot(max(left - x, x - right, 0), max(front - y, y - back, 0)) <= radius:
                return False
        return True

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        if (
            step.get("target_query") == "nesting_support"
            and step["object_id"] == "part2"
            and _is_arx5_robot(state["robot"])
        ):
            support = state["entities"]["part1"]
            bowl = state["entities"]["part2"]
            held_z = state["robot"]["finger_mid_position"][2] - bowl["position"][2]
            # Start the lateral transfer high enough to clear the rim before lowering.
            settings = step["settings"]
            settings["transport_height_m"] = max(
                settings["transport_height_m"],
                _high_rim_z(support) + _ARX5_RIM_CLEARANCE_M + held_z,
            )
        return step

    def expert_target(self, name, state, context, step):
        if name == "tabletop_staging":
            target = deepcopy(state["entities"]["table_support"])
            floor = target["position"][2] + self.staging_geometry()["table_support"][1][2]
            floor = float(floor)
            target.update(position=[*map(float, context["stage_xy"]), floor], floor_z=floor)
            return target
        if name != "nesting_support":
            return super().expert_target(name, state, context, step)
        arx5 = _is_arx5_robot(state["robot"])
        item_id = step["object_id"]
        if item_id != "part2" and not (arx5 and item_id == "part1"):
            return super().expert_target(name, state, context, step)

        from ruabench.experts.bowl_release_clearance import opening_clearance

        support = state["entities"]["part0" if item_id == "part1" else "part1"]
        bowl = state["entities"][item_id]
        step_cfg = {
            **step.get("settings", {}),
            **step.get("settings_by_object", {}).get(item_id, {}),
        }
        width = step_cfg["release_width_m"]
        context[f"{item_id}_release_width"] = width
        if item_id == "part2":
            context["small_release_width"] = width

        normal = [row[2] for row in support["rotation"]]
        root_offset = step_cfg["placement_root_height_m"]
        if arx5:
            root_offset += step_cfg.get("placement_clearance_m", 0.0)
            # Both transfer and lower use the observed center of the seated bowl.
            # Avoid extrapolating its small residual velocity across the planning horizon.
            support_z = support["position"][2]
            # Leave vertical margin for the middle bowl before the gripper opens.
            root_z = support_z + (_ARX5_MIDDLE_RELEASE_HEIGHT_M if item_id == "part1" else 0.036)
            target = dict(
                support,
                floor_z=root_z - root_offset,
                velocity=(0.0, 0.0, 0.0),
            )
        else:
            target = super().expert_target(name, state, context, step)

        min_normal_z = 0.7 if arx5 else 0.9
        if normal[2] > min_normal_z and (
            bowl.get("grasped_by") or bowl.get("grasped") or bowl.get("grasped_by_arms")
        ):
            nominal = (*target["position"][:2], target["floor_z"] + root_offset)
            clearance_fn = _arx5_opening_clearance if arx5 else opening_clearance
            predicted = clearance_fn(state, support, width) + sum(
                (a - b) * n for a, b, n in zip(nominal, bowl["position"], normal)
            )
            desired_clear = 0.005 if item_id == "part1" else 0.006
            max_lift = 0.055 if arx5 else 0.006
            target["floor_z"] += min(max_lift, max(0.0, (desired_clear - predicted) / normal[2]))
        return target

    def expert_condition(self, name, state, context, condition):
        if name == "bowl_staged":
            return self.staged_now(state, condition["object_id"])
        if name == "nesting_release_clear" and _is_arx5_robot(state["robot"]):
            item_id = condition["object_id"]
            item = state["entities"][item_id]
            support = state["entities"][f"part{int(item_id[4:]) - 1}"]
            clearance = item["position"][2] - support["position"][2] - 0.016
            width = context.get(f"{item_id}_release_width", 0.032)
            return bool(
                0.014 <= clearance <= 0.095
                and all(abs(item["position"][k] - support["position"][k]) < 0.006 for k in (0, 1))
                and item["rotation"][2][2] > 0.98
                and sum(v * v for v in item.get("velocity", (0, 0, 0))) < 0.0004
                and _arx5_opening_clearance(state, support, width) >= 0.002
            )
        ready = super().expert_condition(name, state, context, condition)
        if ready and name == "nesting_release_clear" and condition["object_id"] == "part2":
            from ruabench.experts.bowl_release_clearance import opening_clearance

            return (
                opening_clearance(state, state["entities"]["part1"], context["small_release_width"])
                >= 0.002
            )
        return ready

    def seated_now(self, state, i):
        since = self.since.get(f"part_{i}_slot_0")
        return (
            since is not None
            and self.placement_good(state, i, 0)
            and state["sim_time_s"] - since >= self.config.required_dwell_s - 1e-8
        )

    def staged_now(self, state, name):
        since = self._table_contact_since.get(name)
        return since is not None and state["sim_time_s"] - since >= 0.3 - 1e-8

    def evaluate(self, state, **kwargs):
        result = super().evaluate(state, **kwargs)
        now = state["sim_time_s"]
        locations, targets = {}, {}
        for i in range(3):
            name = f"part{i}"
            item = state["entities"][name]
            xy = item["position"][:2]
            forces = item.get("contact_force_n") or {}
            table = (
                not item.get("grasped_by")
                and not item.get("grasped")
                and self.staging_fits(state, name, xy)
                and forces.get("robot_n", 0) < 0.01
                and not any(
                    touching(state, self.paths[name], e.prim_path)
                    for e in self.definitions
                    if e.role == "robot"
                )
                and (
                    touching(state, self.paths[name], self.paths["table_support"])
                    or touching(state, self.paths[name], "/World/Workcell/table_slab")
                )
                and forces.get("net_contact_n", 0) > 0.05
                and all(f.get("robot_n", 0) < 0.01 for f in contact_forces_by_arm(item).values())
                and sum(v * v for v in item["velocity"]) < 0.0025
            )
            if table:
                self._table_contact_since.setdefault(name, now)
            else:
                self._table_contact_since.pop(name, None)
            locations[name] = (
                "receiver"
                if self.seated_now(state, i)
                else "table_support"
                if self.staged_now(state, name)
                else "conveyor"
                if touching(state, self.paths[name], self.paths["conveyor"])
                else None
            )
            targets[name] = dict(
                receiver=list(state["entities"]["carrier5"]["position"][:2]), table_support=list(xy)
            )
        self.audit.observe(state, locations, targets)
        state["bowl_cooperation"] = self.audit.summary()
        details = result.metrics
        points = {
            name: details.get(f"score_{name}", 0)
            for name in (*(n for n, _ in self.placement_scores), "completion")
        }
        subtasks = {name: credit > 0 for name, credit in points.items()}
        return replace(result, metrics=score_details(details, subtasks, points, result.score))

    def state_fields(self):
        return {**super().state_fields(), "bowl_cooperation": self.audit.summary()}
