"""Feedback expert for the dual-ARX5 pour-over coffee task; emits the shared two-arm ee_abs API."""

from dataclasses import dataclass
from math import acos, cos, sin, sqrt

from ruabench.core.types import Pose
from ruabench.task.shared.domain.b_coffee_shared import (
    PROP_ASSETS,
    coffee_landmarks,
    item_pose,
    marker,
)

PLACEMENT_SUPPORTS = {
    "brewer": ("coffee_scale", "coffee_worktop"),
    "kettle": ("kettle_coaster", "coffee_worktop"),
    "grounds_cup": ("dosing_stand", "coffee_worktop"),
    "filter": ("brewer", "filter_tray"),
}


def interpolate_pose(start, end, fraction):
    fraction = max(0.0, min(1.0, fraction))
    a, b = start.orientation_wxyz, end.orientation_wxyz
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    if dot < 0:
        b, dot = tuple(-x for x in b), -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        quaternion = tuple((1 - fraction) * x + fraction * y for x, y in zip(a, b, strict=True))
    else:
        angle = acos(dot)
        quaternion = tuple(
            (sin((1 - fraction) * angle) * x + sin(fraction * angle) * y) / sin(angle)
            for x, y in zip(a, b, strict=True)
        )
    norm = sqrt(sum(value * value for value in quaternion))
    return Pose(
        tuple(
            (1 - fraction) * x + fraction * y
            for x, y in zip(start.position_m, end.position_m, strict=True)
        ),
        tuple(value / norm for value in quaternion),
    )


def pose_close(actual, target, position_tolerance, orientation_tolerance):
    distance = sqrt(
        sum((a - b) ** 2 for a, b in zip(actual.position_m, target.position_m, strict=True))
    )
    dot = abs(
        sum(a * b for a, b in zip(actual.orientation_wxyz, target.orientation_wxyz, strict=True))
    )
    return distance <= position_tolerance and 2 * acos(min(1.0, dot)) <= orientation_tolerance


def rotation_x(angle):
    return Pose((0, 0, 0), (cos(angle / 2), sin(angle / 2), 0, 0))


@dataclass
class Step:
    name: str
    kind: str
    arm: str | None = None
    prop: str | None = None
    target: object = None
    arms: dict | None = None
    condition: object = None
    duration_s: float | None = None


class CoffeeExpert:
    """Coordinated dual-arm picking and pouring, with task observations closing each stage.

    The expert only commands robot TCPs and jaws. Prop poses are never written.
    Liquids and grounds use the task's explicit schematic process model.
    """

    def __init__(self, task, base_poses):
        self.task, self.cfg = task, task.config.expert
        self.base_poses = dict(base_poses)
        if set(base_poses) != {"left", "right"}:
            raise ValueError("coffee expert requires both arm base transforms")
        forward = Pose((0, 0, 0), (2**-0.5, 0, 2**-0.5, 0))
        self.grasp_orientation = {
            "left": forward.orientation_wxyz,
            "right": forward.orientation_wxyz,
        }
        self.widths = dict.fromkeys(base_poses, self.cfg.open_width_m)
        self.held = {}
        self.steps = []
        self.index = 0
        self.phase = "pending"
        self.started_s = None
        self.contact_since = None
        self.seat_latched_pose = None
        self.last_seat_pose = None
        self.pour_hold_pose = None
        self.drain_hold_pose = None
        self.loss_since = {}
        self.failure = None
        self.done = False
        self.last_time = None
        self.idle_poses = None
        self.cached_target = None
        self.cached_arm_targets = None
        self._plan()

    def _measured(self, state):
        return {
            arm: base.compose(Pose(**state["robot_system"]["arms"][arm]["tcp_pose_base"]))
            for arm, base in self.base_poses.items()
        }

    def _chunk(self, poses):
        return {
            "arms": {
                arm: {
                    "kind": "ee_abs",
                    "values": [[[*local.position_m, *local.orientation_wxyz]]],
                    "gripper_width_m": [[[float(self.widths[arm])]]],
                }
                for arm, base in self.base_poses.items()
                for local in [poses[arm].relative_to(base)]
            },
            "synchronization": "shared_start",
        }

    def _tcp(self, state, arm, prop, *, approach=False):
        p = marker(state, prop, "grip")
        if approach:
            # Enter the open side of the handle or collar cleanly from the robot side (-X).
            p = (p[0] - 0.065, p[1], p[2])
        return Pose(p, self.grasp_orientation[arm])

    def _object_tcp(self, arm, target):
        return target.compose(self.held[arm]["tcp_in_prop"])

    def _home(self, prop, height=0):
        spec = self.task.specs[prop]
        return Pose(
            tuple(v + (height if i == 2 else 0) for i, v in enumerate(spec.position)),
            tuple(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
        )

    def _add_move(self, name, arm, target, duration=None):
        self.steps.append(Step(name, "move", arm=arm, target=target, duration_s=duration))

    def _add_dual_move(self, name, left_target, right_target, duration=None):
        self.steps.append(
            Step(
                name,
                "dual_move",
                arms={"left": left_target, "right": right_target},
                duration_s=duration,
            )
        )

    def _move_prop(self, name, arm, target, duration=None):
        self._add_move(name, arm, lambda state: self._object_tcp(arm, target(state)), duration)

    def _pick(self, arm, prop, label, *, skip_approach=False):
        lift_z = 0.135 if prop == "filter" else self.cfg.lift_m
        lift_duration = 1.45 if prop == "filter" else None
        if not skip_approach:
            self.steps.append(Step(label + ".open", "open", arm=arm, prop=prop))
            self._add_move(
                label + ".approach", arm, lambda s: self._tcp(s, arm, prop, approach=True)
            )
        self._add_move(label + ".grasp", arm, lambda s: self._tcp(s, arm, prop))
        self.steps.append(Step(label + ".close", "close", arm=arm, prop=prop))
        self._move_prop(
            label + ".lift",
            arm,
            lambda s: self._offset(item_pose(s["entities"][prop]), (0, 0, lift_z)),
            lift_duration,
        )

    @staticmethod
    def _offset(pose, delta):
        return Pose(
            tuple(a + b for a, b in zip(pose.position_m, delta, strict=True)), pose.orientation_wxyz
        )

    def _place_home(self, arm, prop, label, *, park=True):
        return_duration = 1.6 if prop in {"grounds_cup", "kettle"} else None
        lower_duration = 1.6 if prop == "kettle" else None
        self._move_prop(
            label + ".return",
            arm,
            lambda s: self._return_pose(arm, prop, self.cfg.lift_m),
            return_duration,
        )
        self._move_prop(
            label + ".lower",
            arm,
            lambda s: self._return_pose(arm, prop, 0.010),
            lower_duration,
        )
        self.steps.append(Step(label + ".touchdown", "seat", arm=arm, prop=prop))
        self.steps.append(Step(label + ".release", "open", arm=arm, prop=prop))
        if prop == "grounds_cup":
            self._add_move(
                label + ".retreat", arm, lambda s: self._offset(self.starts[arm], (0, 0, 0.085))
            )
        else:
            self._add_move(
                label + ".retreat",
                arm,
                lambda s: Pose(
                    (
                        self.starts[arm].position_m[0] - 0.060,
                        self.starts[arm].position_m[1],
                        self.starts[arm].position_m[2] + 0.003,
                    ),
                    self.grasp_orientation[arm],
                ),
            )
        if prop in {"brewer", "grounds_cup"}:
            self.steps.append(
                Step(label + ".settle", "wait", condition=lambda s: self.task.home(s, prop))
            )
        if park:
            self._add_move(label + ".park", arm, lambda s: self.idle_poses[arm])

    def _return_pose(self, arm, prop, height=0):
        home = self._home(prop, height)
        if prop != "brewer":
            return home
        relation = Pose((0, 0, 0), self.held[arm]["tcp_in_prop"].orientation_wxyz)
        orientation = Pose((0, 0, 0), self.grasp_orientation[arm]).compose(relation.inverse())
        return Pose(home.position_m, orientation.orientation_wxyz)

    def _seat_tcp(self, state, arm, prop):
        measured = self._measured(state)[arm]
        item = state["entities"][prop]
        contacts = item.get("support_contact_n", {})
        contact = any(contacts.get(sup, 0) > 0.01 for sup in PLACEMENT_SUPPORTS[prop])
        if contact:
            if self.seat_latched_pose is None:
                self.seat_latched_pose = self.last_seat_pose or Pose(
                    measured.position_m, self.starts[arm].orientation_wxyz
                )
            return self.seat_latched_pose, True
        start_pos = self.starts[arm].position_m
        if self.seat_latched_pose is not None:
            new_z = max(start_pos[2] - 0.028, self.seat_latched_pose.position_m[2] - 0.001)
            self.seat_latched_pose = Pose(
                (start_pos[0], start_pos[1], new_z),
                self.starts[arm].orientation_wxyz,
            )
            self.last_seat_pose = self.seat_latched_pose
            return self.seat_latched_pose, False
        elapsed = max(0.0, state["sim_time_s"] - (self.started_s or 0.0))
        dz = min(0.028, max(0.001, elapsed * 0.016))
        self.last_seat_pose = Pose(
            (start_pos[0], start_pos[1], start_pos[2] - dz),
            self.starts[arm].orientation_wxyz,
        )
        return self.last_seat_pose, False

    def _kettle_target(self, state, angle, *, circle=False):
        receiving = marker(state, "brewer", "receiving_center")
        t = state["sim_time_s"] - (self.started_s or 0.0)
        radius = self.cfg.circle_radius_m if circle else 0
        clearance = self.cfg.pour_clearance_m if angle else self.cfg.upright_spout_clearance_m
        outlet = (
            receiving[0] + radius * cos(t * 2.5),
            receiving[1] + radius * sin(t * 2.5),
            receiving[2] + clearance,
        )
        q = rotation_x(angle).compose(Pose((0, 0, 0), (2**-0.5, 0, 0, -(2**-0.5))))
        offset = q.apply(coffee_landmarks()["gooseneck_kettle"]["markers"]["spout_exit"])
        return Pose(tuple(a - b for a, b in zip(outlet, offset, strict=True)), q.orientation_wxyz)

    def _pour(self, label, condition):
        self._move_prop(label + ".align", "right", lambda s: self._kettle_target(s, 0), 1.35)
        self._move_prop(
            label + ".tilt",
            "right",
            lambda s: self._kettle_target(s, self.cfg.kettle_tilt_rad),
            1.8,
        )
        self.steps.append(
            Step(
                label + ".circle",
                "pour",
                arm="right",
                target=self._pour_tcp,
                condition=condition,
            )
        )
        self._move_prop(label + ".stop", "right", lambda s: self._kettle_target(s, 0), 1.5)

    def _pour_tcp(self, state):
        desired = self._kettle_target(state, self.cfg.kettle_tilt_rad, circle=True)
        outlet = desired.apply(coffee_landmarks()["gooseneck_kettle"]["markers"]["spout_exit"])
        actual = marker(state, "kettle", "spout_exit")
        error = tuple(a - b for a, b in zip(outlet, actual, strict=True))
        length = sqrt(sum(v * v for v in error))
        orientation = self._object_tcp("right", desired).orientation_wxyz
        if self.pour_hold_pose is None:
            self.pour_hold_pose = Pose(self._measured(state)["right"].position_m, orientation)
        # Deadband within 5 mm of the 32 mm target radius so the held kettle stays
        # completely steady without feedback chatter while pouring.
        if length <= 0.005:
            return Pose(self.pour_hold_pose.position_m, orientation)
        gain = min(0.25, 0.002 / max(length, 1e-8))
        self.pour_hold_pose = Pose(
            tuple(p + gain * e for p, e in zip(self.pour_hold_pose.position_m, error, strict=True)),
            orientation,
        )
        return self.pour_hold_pose

    def _filter_home(self, state, height=0):
        brewer = item_pose(state["entities"]["brewer"])
        offset = coffee_landmarks()["chemex"]["markers"]["filter_seated_origin"]
        position = brewer.apply((offset[0], offset[1], offset[2] + height))
        return Pose(position, self._home("filter").orientation_wxyz)

    def _filter_standby(self, state):
        brewer_home = self.task.specs["brewer"].position
        return Pose(
            (brewer_home[0] - 0.080, brewer_home[1] + 0.165, 1.155),
            self._home("filter").orientation_wxyz,
        )

    def _dump_target(self, state):
        waste = state["entities"]["waste_water"]["position"]
        outlet = (waste[0], waste[1], waste[2] + 0.165)
        q = rotation_x(self.cfg.brewer_tilt_rad).compose(
            Pose((0, 0, 0), self._home("brewer").orientation_wxyz)
        )
        offset = q.apply(coffee_landmarks()["chemex"]["markers"]["pour_lip"])
        return Pose(tuple(a - b for a, b in zip(outlet, offset, strict=True)), q.orientation_wxyz)

    def _above_waste(self, state):
        waste = state["entities"]["waste_water"]["position"]
        return Pose(
            (waste[0], waste[1] + 0.15, waste[2] + 0.135), self._home("brewer").orientation_wxyz
        )

    def _drain_tcp(self, state):
        measured = self._measured(state)["left"]
        desired = self._dump_target(state)
        target_lip = desired.apply(coffee_landmarks()["chemex"]["markers"]["pour_lip"])
        actual_lip = marker(state, "brewer", "pour_lip")
        error = tuple(a - b for a, b in zip(target_lip, actual_lip, strict=True))
        distance = sqrt(sum(v * v for v in error))
        base_pose = self.drain_hold_pose or measured
        if distance <= 0.0045:
            self.drain_hold_pose = Pose(base_pose.position_m, self.starts["left"].orientation_wxyz)
            return self.drain_hold_pose
        gain = min(0.25, 0.003 / max(distance, 1e-8))
        self.drain_hold_pose = Pose(
            tuple(p + gain * e for p, e in zip(base_pose.position_m, error, strict=True)),
            self.starts["left"].orientation_wxyz,
        )
        return self.drain_hold_pose

    def _dose_target(self, state, angle=None):
        receiving = marker(state, "filter", "receiving_center")
        outlet = (receiving[0], receiving[1], receiving[2] + 0.095)
        angle = self.cfg.cup_tilt_rad if angle is None else angle
        q = rotation_x(angle).compose(Pose((0, 0, 0), (0, 0, 0, 1)))
        offset = q.apply(coffee_landmarks()["dosing_cup"]["markers"]["pour_lip"])
        return Pose(tuple(a - b for a, b in zip(outlet, offset, strict=True)), q.orientation_wxyz)

    @staticmethod
    def _discard_target(state, height):
        tray = state["entities"]["filter_tray"]["position"]
        return Pose((tray[0], tray[1], tray[2] + height), (0, 0, 0, 1))

    def _plan(self):
        # Stage 1: Rinse filter with lidded gooseneck kettle
        self._pick("right", "kettle", "rinse.pick_kettle")
        self._pour("rinse", lambda s: s["coffee"]["rinse_done"])
        self._place_home("right", "kettle", "rinse.kettle", park=False)

        # Stage 2: Coordinated bimanual rinse-water drain
        # Keep >=165 mm lateral Y separation between left and right grippers at all times.
        self.steps.append(Step("drain.hold_filter.open", "open", arm="right", prop="filter"))
        self.steps.append(Step("drain.pick_brewer.open", "open", arm="left", prop="brewer"))
        self._add_dual_move(
            "drain.bimanual_approach",
            lambda s: Pose(
                (
                    s["entities"]["brewer"]["position"][0] - 0.115,
                    s["entities"]["brewer"]["position"][1] - 0.165,
                    s["entities"]["brewer"]["position"][2] + 0.105,
                ),
                self.grasp_orientation["left"],
            ),
            lambda s: self._tcp(s, "right", "filter", approach=True),
            1.35,
        )
        self._pick("right", "filter", "drain.hold_filter", skip_approach=True)
        self._add_dual_move(
            "drain.park_filter",
            lambda s: self._tcp(s, "left", "brewer", approach=True),
            lambda s: self._object_tcp("right", self._filter_standby(s)),
            1.35,
        )
        self._pick("left", "brewer", "drain.pick_brewer", skip_approach=True)
        self._move_prop("drain.position_above_waste", "left", self._above_waste, 1.4)
        self._move_prop("drain.tip_brewer", "left", self._dump_target, 1.9)
        self.steps.append(
            Step(
                "drain.empty_water",
                "drain",
                arm="left",
                target=self._drain_tcp,
                condition=lambda s: s["coffee"]["rinse_drained"],
            )
        )
        self._place_home("left", "brewer", "drain.brewer", park=False)
        # Left arm parks at home AT THE SAME TIME Right arm brings filter high coaxially above the Chemex.
        self._add_dual_move(
            "drain.replace_filter_above",
            lambda s: self.idle_poses["left"],
            lambda s: self._object_tcp("right", self._filter_home(s, 0.135)),
            1.45,
        )
        self._move_prop(
            "drain.replace_filter", "right", lambda s: self._filter_home(s, 0.014), 1.45
        )
        self.steps.append(Step("drain.filter_touchdown", "seat", arm="right", prop="filter"))
        self.steps.append(Step("drain.release_filter", "open", arm="right", prop="filter"))
        self._add_move(
            "drain.retreat_right",
            "right",
            lambda s: self._offset(self.starts["right"], (-0.065, 0, 0.032)),
        )
        self._add_move("drain.park_right", "right", lambda s: self.idle_poses["right"])
        self.steps.append(
            Step(
                "drain.wait_ready",
                "wait",
                condition=lambda s: s["coffee"]["phase"] == "add_grounds",
            )
        )

        # Stage 3: Dose 20 g coffee grounds inward from right dosing stand
        self._pick("right", "grounds_cup", "grounds.pick_cup")
        self._move_prop("grounds.align_cup", "right", lambda s: self._dose_target(s, 0))
        self._move_prop("grounds.tip_cup", "right", self._dose_target, 1.8)
        self.steps.append(
            Step(
                "grounds.dose",
                "wait",
                condition=lambda s: s["coffee"]["grounds_g"] >= self.task.config.grounds_g,
            )
        )
        self._move_prop("grounds.untilt_cup", "right", lambda s: self._dose_target(s, 0), 1.2)
        self._place_home("right", "grounds_cup", "grounds.cup")
        self.steps.append(
            Step("grounds.wait_ready", "wait", condition=lambda s: s["coffee"]["phase"] == "pour_1")
        )

        # Stage 4: Three-stage spiral pour-over with bloom and drawdown waits
        self._pick("right", "kettle", "brew.pick_kettle")
        for index in range(3):
            self._pour(
                f"brew.pour_{index + 1}",
                lambda s, i=index: s["coffee"]["water_g"] >= self.task.config.pour_targets_g[i],
            )
            if index < 2:
                self.steps.append(
                    Step(
                        f"brew.wait_{index + 1}",
                        "wait",
                        condition=lambda s, i=index: s["coffee"]["phase"] == f"pour_{i + 2}",
                    )
                )
        self._place_home("right", "kettle", "brew.kettle", park=False)

        # Stage 5: Right arm parks home while Left arm prepares for filter disposal
        self.steps.append(Step("cleanup.pick_filter.open", "open", arm="left", prop="filter"))
        self._add_dual_move(
            "cleanup.bimanual_prep",
            lambda s: self._tcp(s, "left", "filter", approach=True),
            lambda s: self.idle_poses["right"],
            1.35,
        )
        self.steps.append(
            Step(
                "brew.wait_drawdown",
                "wait",
                condition=lambda s: s["coffee"]["phase"] == "discard_filter",
            )
        )
        self._pick("left", "filter", "cleanup.pick_filter", skip_approach=True)
        self._move_prop(
            "cleanup.move_filter", "left", lambda s: self._discard_target(s, 0.125), 1.45
        )
        self._move_prop(
            "cleanup.lower_filter", "left", lambda s: self._discard_target(s, 0.016), 1.35
        )
        self.steps.append(Step("cleanup.filter_touchdown", "seat", arm="left", prop="filter"))
        self.steps.append(Step("cleanup.release_filter", "open", arm="left", prop="filter"))
        self._add_move(
            "cleanup.retreat_left",
            "left",
            lambda s: self._offset(self.starts["left"], (0, 0, 0.12)),
        )
        self._add_move("cleanup.park_left", "left", lambda s: self.idle_poses["left"], 1.4)
        self.steps.append(
            Step(
                "cleanup.wait_success",
                "wait",
                condition=lambda s: s["coffee"]["phase"] == "complete",
            )
        )

    def _start(self, state, measured):
        step = self.steps[self.index]
        self.phase = step.name
        self.started_s = state["sim_time_s"]
        self.starts = dict(measured)
        if self.idle_poses is None:
            self.idle_poses = dict(measured)
        for arm, held in self.held.items():
            held["tcp_in_prop"] = measured[arm].relative_to(
                item_pose(state["entities"][held["prop"]])
            )
        self.contact_since = None
        self.seat_latched_pose = None
        self.last_seat_pose = None
        self.pour_hold_pose = None
        self.drain_hold_pose = None
        self.cached_target = None
        self.cached_arm_targets = None
        if step.kind == "move":
            self.cached_target = step.target(state)
        elif step.kind == "dual_move":
            self.cached_arm_targets = {arm: fn(state) for arm, fn in step.arms.items()}

    def step(self, state):
        now = state["sim_time_s"]
        if self.last_time is not None and now < self.last_time:
            raise ValueError("coffee expert time must be monotonic")
        self.last_time = now
        measured = self._measured(state)
        if self.failure or self.done:
            return self._chunk(measured)
        if self.started_s is None:
            self._start(state, measured)
        step = self.steps[self.index]
        elapsed = now - self.started_s
        if elapsed > self.cfg.phase_timeout_s:
            self.failure = f"{self.phase}: feedback timeout"
            return self._chunk(measured)
        for arm, held in self.held.items():
            if step.kind == "open" and arm == step.arm:
                continue
            if self.task.held(state, held["prop"], arm):
                self.loss_since.pop(arm, None)
            else:
                self.loss_since.setdefault(arm, now)
                if now - self.loss_since[arm] > 0.4:
                    self.failure = f"{self.phase}: {arm} lost {held['prop']}"
                    return self._chunk(measured)
        targets = dict(self.starts)
        complete = False
        if step.kind == "move":
            duration = step.duration_s or self.cfg.move_duration_s
            s = min(1.0, elapsed / duration)
            fraction = s * s * s * (10 - 15 * s + 6 * s * s)
            targets[step.arm] = interpolate_pose(
                self.starts[step.arm], self.cached_target, fraction
            )
            complete = elapsed >= duration and pose_close(
                measured[step.arm],
                self.cached_target,
                self.cfg.position_tolerance_m,
                self.cfg.orientation_tolerance_rad,
            )
        elif step.kind == "dual_move":
            duration = step.duration_s or self.cfg.move_duration_s
            s = min(1.0, elapsed / duration)
            fraction = s * s * s * (10 - 15 * s + 6 * s * s)
            for arm, goal in self.cached_arm_targets.items():
                targets[arm] = interpolate_pose(self.starts[arm], goal, fraction)
            complete = elapsed >= duration and all(
                pose_close(
                    measured[arm],
                    goal,
                    self.cfg.position_tolerance_m,
                    self.cfg.orientation_tolerance_rad,
                )
                for arm, goal in self.cached_arm_targets.items()
            )
        elif step.kind == "close":
            width = coffee_landmarks()[PROP_ASSETS[step.prop]]["grip"]["width_m"]
            squeeze = (
                0.013
                if step.prop == "kettle"
                else (
                    0.010
                    if step.prop == "grounds_cup"
                    else (0.006 if step.prop == "filter" else 0.008)
                )
            )
            self.widths[step.arm] = max(0.001, width - squeeze)
            if self.task.held(state, step.prop, step.arm):
                if self.contact_since is None:
                    self.contact_since = now
                complete = now - self.contact_since >= self.cfg.close_dwell_s
                if complete:
                    self.held[step.arm] = {
                        "prop": step.prop,
                        "tcp_in_prop": measured[step.arm].relative_to(
                            item_pose(state["entities"][step.prop])
                        ),
                    }
            else:
                self.contact_since = None
        elif step.kind == "open":
            releasing = self.held.get(step.arm, {}).get("prop") == step.prop
            if releasing and step.prop == "brewer":
                self.widths[step.arm] = self.cfg.brewer_release_width_m
            elif releasing and step.prop == "grounds_cup":
                self.widths[step.arm] = self.cfg.open_width_m
            elif step.prop == "filter":
                self.widths[step.arm] = min(self.cfg.open_width_m, 0.050)
            else:
                self.widths[step.arm] = min(
                    self.cfg.open_width_m, 0.078 if step.prop == "brewer" else 0.045
                )
            width = state["robot_system"]["arms"][step.arm]["gripper_width_m"]
            complete = (
                elapsed >= 0.20
                and width >= self.widths[step.arm] - 0.003
                and not self.task.held(state, step.prop, step.arm)
            )
            if complete:
                self.held.pop(step.arm, None)
                self.loss_since.pop(step.arm, None)
        elif step.kind == "seat":
            targets[step.arm], supported = self._seat_tcp(state, step.arm, step.prop)
            if supported:
                if self.contact_since is None:
                    self.contact_since = now
                complete = now - self.contact_since >= 0.15
            else:
                self.contact_since = None
        elif step.kind in {"pour", "drain"}:
            targets[step.arm] = step.target(state)
            complete = step.condition(state)
        elif step.kind == "wait":
            complete = step.condition(state)
        else:
            raise ValueError(f"unknown coffee expert step {step.kind}")
        command = self._chunk(targets)
        if complete:
            self.index += 1
            if self.index == len(self.steps):
                self.done = True
                self.phase = "complete"
            else:
                self._start(state, measured)
        return command
