"""Feedback-driven task-side expert for the draft interface, not an Isaac driver.

Calibration, coordinated motion preparation, receipt decoding, controlled stop,
and idle clock advancement MUST be supplied. None is implemented by teleporting
objects. Tests supply explicitly synthetic implementations of these boundaries.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import atan2, cos, isfinite, sin
from numbers import Integral

import numpy as np

from ruabench.core.types import Pose
from ruabench.env.planner.geometry import rotation_distance
from ruabench.task.base import TaskStatus

from .bridge import MissingCapability, is_finite_scalar, numbers
from .schema import holding_arms, lid_angle


@dataclass(frozen=True)
class ExecutionReceipt:
    """Local normalized receipt; the draft does NOT specify these return keys.

    A decoder may wait on a backend ticket. Only completed/rejected/failed are
    accepted here; accepting a queued ticket as completed would skip feedback.
    Times must be actual backend simulation times, never invented by this class.
    """

    status: str
    received_s: float
    finished_s: float
    started_s: float | None = None
    reason: str = ""

    def __post_init__(self):
        if self.status not in {"completed", "rejected", "failed"}:
            raise ValueError("receipt must resolve to completed, rejected or failed")
        numbers([self.received_s, self.finished_s], (2,))
        if not 0 <= self.received_s <= self.finished_s:
            raise ValueError("invalid receipt times")
        if self.started_s is not None:
            numbers(self.started_s, ())
            if not self.received_s <= self.started_s <= self.finished_s:
                raise ValueError("invalid execution start time")
        if self.status == "completed" and self.started_s is None:
            raise ValueError("completed receipt requires recorded start time")


@dataclass(frozen=True)
class WorldCommand:
    pose: Pose
    gripper_width_m: float

    def __post_init__(self):
        if float(numbers(self.gripper_width_m, ())) < 0:
            raise ValueError("world command requires a nonnegative physical width")


@dataclass(frozen=True)
class ToolboxCalibration:
    """Task grasp/hinge calibration, deliberately without unverified defaults.

    lid_closed_in_box is the closed lid's body frame, hinge pivot/axis are in the
    box frame, and each *_tcp offset maps the object frame to the declared TCP.
    Widths are per-role physical meters, NOT normalized gripper commands.
    """

    lid_closed_in_box: Pose
    lid_tcp: Pose
    tool_tcp: Pose
    hinge_pivot_box_m: tuple
    hinge_axis_box: tuple
    lid_open_width_m: float
    lid_grasp_width_m: float
    tool_open_width_m: float
    tool_grasp_width_m: float
    approach_m: float
    extraction_raise_m: float
    open_angle_rad: float
    opening_increment_rad: float
    tool_approach_m: float | None = None
    tool_alignment_height_m: float | None = None
    tool_alignment_orientation_world: tuple = (1, 0, 0, 0)
    extraction_rotation_world: tuple = (1, 0, 0, 0)
    tool_overhead_height_m: float | None = None
    tool_entry_x_box_m: float | None = None
    tool_vertical: bool = False
    tool_vertical_half_turn: bool = False
    tool_orient_position_box_m: tuple | None = None
    tool_entry_min_world_y_m: float | None = None
    extraction_shift_world_m: tuple = (0, 0, 0)
    prepare_tool_orientation_world: tuple | None = None
    prepare_tool_position_world_m: tuple | None = None
    # Directed retrieval is opt-in; older recipes retain their original path.
    active_reach_min_world_y_m: float | None = None
    retrieval_clearance_box_m: float | None = None
    retract_shift_world_m: tuple = (-0.055, 0.065, 0.0)
    retract_yaw_rad: float = -0.5235987755982988

    def __post_init__(self):
        numbers(self.hinge_pivot_box_m, (3,))
        axis = numbers(self.hinge_axis_box, (3,))
        if abs(np.linalg.norm(axis) - 1) > 1e-6:
            raise ValueError("hinge axis must be normalized")
        widths = numbers(
            [
                self.lid_open_width_m,
                self.lid_grasp_width_m,
                self.tool_open_width_m,
                self.tool_grasp_width_m,
            ]
        )
        if (
            min(widths) < 0
            or self.lid_open_width_m <= self.lid_grasp_width_m
            or self.tool_open_width_m <= self.tool_grasp_width_m
        ):
            raise ValueError("calibrated open widths must exceed grasp widths")
        values = numbers(
            [
                self.approach_m,
                self.extraction_raise_m,
                self.open_angle_rad,
                self.opening_increment_rad,
            ]
        )
        if (
            min(values) <= 0
            or self.open_angle_rad > 1.45
            or self.opening_increment_rad > self.open_angle_rad
        ):
            raise ValueError("invalid calibration distances or hinge angles")
        for value in (
            self.tool_approach_m,
            self.tool_alignment_height_m,
            self.tool_overhead_height_m,
        ):
            if value is not None and (not is_finite_scalar(value) or value <= 0):
                raise ValueError("optional approach heights must be positive finite meters")
        for orientation in (self.tool_alignment_orientation_world, self.extraction_rotation_world):
            if abs(np.linalg.norm(numbers(orientation, (4,))) - 1) > 1e-6:
                raise ValueError("calibration rotation must be a normalized wxyz quaternion")
        if self.tool_entry_x_box_m is not None and not isfinite(self.tool_entry_x_box_m):
            raise ValueError("tool entry coordinate must be finite meters in the box frame")
        if self.tool_overhead_height_m is not None:
            if (
                self.tool_alignment_height_m is None
                or self.tool_entry_x_box_m is None
                or self.tool_overhead_height_m <= self.tool_alignment_height_m
            ):
                raise ValueError(
                    "overhead entry requires a lower alignment height and an explicit front corridor"
                )
        if not isinstance(self.tool_vertical, (bool, np.bool_)):
            raise ValueError("tool_vertical must be boolean")
        if not isinstance(self.tool_vertical_half_turn, (bool, np.bool_)):
            raise ValueError("tool_vertical_half_turn must be boolean")
        if self.tool_vertical_half_turn and not self.tool_vertical:
            raise ValueError("half turn requires vertical grasp")
        if self.tool_orient_position_box_m is not None:
            numbers(self.tool_orient_position_box_m, (3,))
            if not self.tool_vertical:
                raise ValueError("outside orientation stage requires vertical grasp calibration")
        if self.tool_entry_min_world_y_m is not None and not isfinite(
            self.tool_entry_min_world_y_m
        ):
            raise ValueError("entry threshold must be finite world meters")
        shift = numbers(self.extraction_shift_world_m, (3,))
        if abs(shift[2]) > 1e-12:
            raise ValueError("vertical extraction distance belongs in extraction_raise_m")
        if self.prepare_tool_orientation_world is not None:
            if abs(np.linalg.norm(numbers(self.prepare_tool_orientation_world, (4,))) - 1) > 1e-6:
                raise ValueError("preparation orientation must be normalized wxyz")
        if self.prepare_tool_position_world_m is not None:
            numbers(self.prepare_tool_position_world_m, (3,))
            if self.prepare_tool_orientation_world is None:
                raise ValueError("preparation position requires an explicit orientation")

        if self.active_reach_min_world_y_m is not None:
            numbers(self.active_reach_min_world_y_m, ())
            if self.prepare_tool_orientation_world is None or not self.tool_vertical:
                raise ValueError("active reach requires prepared vertical tool control")
        if self.retrieval_clearance_box_m is not None:
            if float(numbers(self.retrieval_clearance_box_m, ())) <= 0:
                raise ValueError("retrieval clearance must be positive")
            shift = numbers(self.retract_shift_world_m, (3,))
            if abs(shift[2]) > 1e-12 or np.linalg.norm(shift[:2]) <= 0:
                raise ValueError("retract must include horizontal displacement only")
            if not 0 < abs(float(numbers(self.retract_yaw_rad, ()))) <= np.pi / 4:
                raise ValueError("retract requires a bounded simultaneous wrist turn")


def entity_pose(item):
    """Convert a validated right-handed rotation matrix to wxyz without SciPy."""
    matrix = numbers(item["rotation"], (3, 3))
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(matrix), 1, atol=1e-5
    ):
        raise ValueError("invalid entity rotation")
    trace = float(np.trace(matrix))
    if trace > 0:
        s = (trace + 1) ** 0.5 * 2
        quat = (
            s / 4,
            (matrix[2, 1] - matrix[1, 2]) / s,
            (matrix[0, 2] - matrix[2, 0]) / s,
            (matrix[1, 0] - matrix[0, 1]) / s,
        )
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = (1 + matrix[i, i] - matrix[j, j] - matrix[k, k]) ** 0.5 * 2
        quat = [0.0] * 4
        quat[0], quat[i + 1] = (matrix[k, j] - matrix[j, k]) / s, s / 4
        quat[j + 1], quat[k + 1] = (
            (matrix[j, i] + matrix[i, j]) / s,
            (matrix[k, i] + matrix[i, k]) / s,
        )
    return Pose(
        tuple(float(x) for x in numbers(item["position"], (3,))), tuple(float(x) for x in quat)
    )


def policy_view(state, *, revealed):
    """Remove hidden tool poses and ALL non-target poses before motion planning.

    This is an oracle geometry expert after measured visibility, not an RGB
    localization policy. The full scoring state never reaches the target planner.
    """
    entities = {key: deepcopy(state["entities"][key]) for key in ("toolbox", "lid")}
    if "delivery_pad" in state["entities"]:
        entities["delivery_pad"] = deepcopy(state["entities"]["delivery_pad"])
    if revealed and "wrench" in state["toolbox_measurements"]["visible_tools"]:
        entities["wrench"] = deepcopy(state["entities"]["wrench"])
    return {
        "sim_time_s": state["sim_time_s"],
        "entities": entities,
        "robot_system": deepcopy(state["robot_system"]),
        "target_revealed": bool(revealed),
    }


def vertical_tool_grasp(tool, offset, half_turn=False):
    """TCP +Z points world down, closing +Y follows the tool's horizontal side.

    X5A metadata maps TCP +Z to link6 +X. Preserve measured tool yaw, not its
    small resting roll/pitch, so descent is explicitly vertical in world space.
    """
    along = np.asarray(tool.apply((1, 0, 0))) - tool.position_m
    if np.linalg.norm(along[:2]) < 0.5:
        raise MissingCapability("tool longitudinal axis is not sufficiently horizontal")
    yaw = atan2(along[1], along[0])
    result = Pose(tuple(tool.apply(offset.position_m)), (cos(yaw / 2), 0, 0, sin(yaw / 2))).compose(
        Pose((0, 0, 0), (0, 1, 0, 0))
    )
    return result.compose(Pose((0, 0, 0), (0, 0, 0, 1))) if half_turn else result


class CalibratedToolboxTargets:
    """Generate world TCP endpoints. A separate planner must validate full paths."""

    # Staged post-release withdrawal (world metres): a short vertical lift that
    # clears the open fingers from the placed tool, then a low withdrawal toward
    # the tool arm's base (signs follow that base). Its endpoint is >= 0.14 m
    # from the grasp, beyond the 0.12 m release-distance requirement.
    RETREAT_LIFT_M = 0.025
    RETREAT_WITHDRAW_M = (0.15, 0.02, 0.045)

    def __init__(self, calibration: ToolboxCalibration, *, staged_delivery_retreat=False):
        self.calibration = calibration
        self.staged_delivery_retreat = staged_delivery_retreat
        self.delivery = None
        self.tool_geometry = None
        self.reset()

    def reset(self):
        self.extraction_pose = None
        self.extraction_start_pose = None
        self.extraction_start_box = None
        self.retract_pose = None
        self.tool_lift_pose = None
        self.preparation_pose = None
        self.delivery_place_pose = None
        self.delivery_clear_pose = None
        self.delivery_transfer_pose = None
        self.delivery_align_pose = None
        self.delivery_retreat_pose = None
        self.delivery_lift_pose = None
        self.delivery_lifted = False

    def configure_delivery(self, config, geometry_points):
        self.delivery = config
        self.tool_geometry = np.asarray(geometry_points, dtype=float)
        if (
            self.tool_geometry.ndim != 2
            or self.tool_geometry.shape[1] != 3
            or not np.isfinite(self.tool_geometry).all()
        ):
            raise ValueError("delivery requires the measured asset hull")

    def measured_tool_clearance(self, view):
        """Whole measured target hull in the current box frame, after visibility."""
        if self.tool_geometry is None or "wrench" not in view["entities"]:
            raise MissingCapability("minimum lift requires visible target and actual hull")
        tool = entity_pose(view["entities"]["wrench"])
        box = entity_pose(view["entities"]["toolbox"])
        local = tool.relative_to(box)
        return min(local.apply(tuple(map(float, point)))[2] for point in self.tool_geometry)

    def aligned_visible_target(self, view):
        c = self.calibration
        if c.active_reach_min_world_y_m is None:
            return True
        if "wrench" not in view["entities"]:
            return False
        target = vertical_tool_grasp(
            entity_pose(view["entities"]["wrench"]), c.tool_tcp, c.tool_vertical_half_turn
        )
        return target.position_m[1] >= c.active_reach_min_world_y_m

    def _directed_extraction(self, phase, view, tool_arm, robots):
        c = self.calibration
        arm = view["robot_system"]["arms"][tool_arm]
        tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
        measured = robots.specs[tool_arm].base_pose_world.compose(
            Pose(tuple(tcp[:3]), tuple(tcp[3:]))
        )
        if self.extraction_start_pose is None:
            self.extraction_start_pose = measured
            self.extraction_start_box = entity_pose(view["entities"]["toolbox"])
            self.extraction_pose = measured
        if phase == "extract":
            box = entity_pose(view["entities"]["toolbox"])
            vertical = box.apply((0.0, 0.0, 1.0))[2] - box.position_m[2]
            if vertical < 0.99:
                raise MissingCapability("minimum vertical lift requires a level box")
            deficit = max(0.0, c.retrieval_clearance_box_m - self.measured_tool_clearance(view))
            # While below the transition height, command a step larger than the
            # tracking error. Retraction still requires the measured hull to clear.
            if 0.0 < deficit < 0.001:
                deficit = 0.001
            height = max(
                self.extraction_pose.position_m[2], measured.position_m[2] + deficit / vertical
            )
            if height - self.extraction_start_pose.position_m[2] > c.extraction_raise_m + 0.04:
                raise MissingCapability("observed grasp slip exceeds bounded minimum-lift budget")
            # Lift in the moving box's vertical column, with no abrupt lateral
            # extraction offset. Retraction begins only after whole-hull clearance.
            tracked = box.compose(self.extraction_start_pose.relative_to(self.extraction_start_box))
            self.extraction_pose = Pose(
                (*tracked.position_m[:2], float(height)),
                self.extraction_start_pose.orientation_wxyz,
            )
            return WorldCommand(self.extraction_pose, c.tool_grasp_width_m)
        if self.retract_pose is None:
            yaw = Pose((0, 0, 0), (cos(c.retract_yaw_rad / 2), 0, 0, sin(c.retract_yaw_rad / 2)))
            orientation = yaw.compose(Pose((0, 0, 0), measured.orientation_wxyz)).orientation_wxyz
            self.retract_pose = Pose(
                tuple(float(a + b) for a, b in zip(measured.position_m, c.retract_shift_world_m)),
                orientation,
            )
        # One SE(3) endpoint: native interpolation advances translation and
        # orientation with a common fraction; no turn-then-retract stage.
        return WorldCommand(self.retract_pose, c.tool_grasp_width_m)

    def _delivery_command(self, phase, view, tool_arm, robots):
        c, d = self.calibration, self.delivery
        if d is None:
            raise MissingCapability("delivery calibration is absent")
        if self.delivery_place_pose is None:
            if "wrench" not in view["entities"]:
                raise MissingCapability("delivery alignment requires a revealed visible target")
            tool = entity_pose(view["entities"]["wrench"])
            pad = view["entities"]["delivery_pad"]
            arm = view["robot_system"]["arms"][tool_arm]
            tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
            measured = robots.specs[tool_arm].base_pose_world.compose(
                Pose(tuple(tcp[:3]), tuple(tcp[3:]))
            )
            # Preserve the measured grasp transform, not an assumed perfect grip.
            tcp_in_tool = measured.relative_to(tool)
            rotation = np.asarray(view["entities"]["wrench"]["rotation"])
            bottom = float((self.tool_geometry @ rotation.T)[:, 2].min())
            top = pad["position"][2] + pad["half_size"][2]
            tool_goal = Pose(
                (
                    pad["position"][0] + 0.02,
                    pad["position"][1] + 0.065,
                    top - bottom + d.release_gap_m,
                ),
                tool.orientation_wxyz,
            )
            self.delivery_place_pose = tool_goal.compose(tcp_in_tool)
            p = self.delivery_place_pose
            height = max(d.transfer_height_m, measured.position_m[2])
            clear_height = max(d.transfer_height_m + 0.015, measured.position_m[2])
            # Retreat toward the right-side lane before crossing behind the lid.
            # Every segment still requires the full native collision check.
            self.delivery_clear_pose = Pose(
                (measured.position_m[0], d.transfer_lane_y_m, clear_height),
                measured.orientation_wxyz,
            )
            base_x = float(robots.specs[tool_arm].base_pose_world.position_m[0])
            transfer_x = max(p.position_m[0], base_x + 0.19)
            self.delivery_transfer_pose = Pose(
                (transfer_x, d.transfer_lane_y_m, height), p.orientation_wxyz
            )
            self.delivery_align_pose = Pose(
                (*p.position_m[:2], min(height, p.position_m[2] + 0.06)), p.orientation_wxyz
            )
            self.delivery_retreat_pose = Pose(
                (
                    p.position_m[0],
                    p.position_m[1] + 0.09,
                    p.position_m[2] + d.withdraw_distance_m + 0.01,
                ),
                p.orientation_wxyz,
            )
            if self.staged_delivery_retreat:
                # The lid arm's forearm crosses above the pad while it holds the
                # lid of the moving box. A tall vertical withdrawal raises the
                # tool arm's elbow into it, so lift only clear of the tool,
                # then withdraw low, toward the tool arm's own base.
                base = robots.specs[tool_arm].base_pose_world.position_m
                sx = 1.0 if base[0] >= p.position_m[0] else -1.0
                sy = 1.0 if base[1] >= p.position_m[1] else -1.0
                self.delivery_lift_pose = Pose(
                    (*p.position_m[:2], p.position_m[2] + self.RETREAT_LIFT_M),
                    p.orientation_wxyz,
                )
                dx, dy, dz = self.RETREAT_WITHDRAW_M
                self.delivery_retreat_pose = Pose(
                    (
                        p.position_m[0] + sx * dx,
                        p.position_m[1] + sy * dy,
                        p.position_m[2] + dz,
                    ),
                    p.orientation_wxyz,
                )
        if self.staged_delivery_retreat and phase in {"retreat", "settle"}:
            if not self.delivery_lifted:
                arm = view["robot_system"]["arms"][tool_arm]
                tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
                height = (
                    robots.specs[tool_arm]
                    .base_pose_world.compose(Pose(tuple(tcp[:3]), tuple(tcp[3:])))
                    .position_m[2]
                )
                self.delivery_lifted = height >= self.delivery_lift_pose.position_m[2] - 0.004
        pose = (
            self.delivery_lift_pose
            if self.staged_delivery_retreat
            and phase in {"retreat", "settle"}
            and not self.delivery_lifted
            else self.delivery_clear_pose
            if phase == "clear_delivery"
            else self.delivery_transfer_pose
            if phase == "transfer"
            else self.delivery_align_pose
            if phase == "align_delivery"
            else self.delivery_retreat_pose
            if phase in {"retreat", "settle"}
            else self.delivery_place_pose
        )
        open_width = min(robots.specs[tool_arm].gripper_range_m[1], d.open_width_min_m + 0.01)
        if open_width < d.open_width_min_m:
            raise MissingCapability("selected gripper cannot meet release width")
        width = open_width if phase in {"release", "retreat", "settle"} else c.tool_grasp_width_m
        return WorldCommand(pose, width)

    def __call__(self, phase, view, *, lid_arm, tool_arm, robots):
        c, entities = self.calibration, view["entities"]
        box = entity_pose(entities["toolbox"])
        lid = entity_pose(entities["lid"])
        lid_tcp = lid.compose(c.lid_tcp)
        lid_width = c.lid_open_width_m
        if phase == "approach_lid":
            lid_tcp = Pose(
                tuple(
                    p + (c.approach_m if i == 2 else 0) for i, p in enumerate(lid_tcp.position_m)
                ),
                lid_tcp.orientation_wxyz,
            )
        elif phase not in {"descend_lid"}:
            lid_width = c.lid_grasp_width_m
        if phase in {
            "open_lid",
            "reveal",
            "orient_tool",
            "lift_tool",
            "transit_tool",
            "align_tool",
            "approach_tool",
            "descend_tool",
            "grasp_tool",
            "extract",
            "retract_rotate",
            "hold",
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
            "release",
            "retreat",
            "settle",
        }:
            angle = c.open_angle_rad
            if phase == "open_lid":
                current_angle = max(0, lid_angle(entities["toolbox"], entities["lid"]))
                target_angle = current_angle + c.opening_increment_rad
                if current_angle <= 0.06:
                    target_angle = max(target_angle, 0.22)
                angle = min(angle, target_angle)
            rotation = Pose(
                (0, 0, 0), (cos(angle / 2), *(sin(angle / 2) * a for a in c.hinge_axis_box))
            )
            pivot = Pose(tuple(c.hinge_pivot_box_m))
            opened = pivot.compose(rotation).compose(pivot.inverse()).compose(c.lid_closed_in_box)
            lid_tcp = box.compose(opened).compose(c.lid_tcp)
        commands = {lid_arm: WorldCommand(lid_tcp, lid_width)}
        if phase in {"open_lid", "reveal"} and c.prepare_tool_orientation_world is not None:
            if self.preparation_pose is None:
                arm = view["robot_system"]["arms"][tool_arm]
                tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
                measured = robots.specs[tool_arm].base_pose_world.compose(
                    Pose(tuple(tcp[:3]), tuple(tcp[3:]))
                )
                self.preparation_pose = Pose(
                    c.prepare_tool_position_world_m or measured.position_m,
                    c.prepare_tool_orientation_world,
                )
            # This fixed clear pose uses only robot state; no hidden tool pose.
            commands[tool_arm] = WorldCommand(self.preparation_pose, c.tool_open_width_m)
        if phase in {
            "clear_delivery",
            "transfer",
            "align_delivery",
            "place",
            "release",
            "retreat",
            "settle",
        }:
            commands[tool_arm] = self._delivery_command(phase, view, tool_arm, robots)
        if phase in {
            "orient_tool",
            "lift_tool",
            "transit_tool",
            "align_tool",
            "approach_tool",
            "descend_tool",
            "grasp_tool",
        }:
            if "wrench" not in entities:
                # Keep tracking the lid; never query an occluded tool's truth pose.
                return commands
            tool = entity_pose(entities["wrench"])
            tool_tcp = (
                vertical_tool_grasp(tool, c.tool_tcp, c.tool_vertical_half_turn)
                if c.tool_vertical
                else tool.compose(c.tool_tcp)
            )
            if phase == "orient_tool":
                if c.tool_orient_position_box_m is None:
                    raise MissingCapability("outside orientation point is missing")
                tool_tcp = Pose(
                    tuple(box.apply(c.tool_orient_position_box_m)), tool_tcp.orientation_wxyz
                )
            elif phase == "lift_tool":
                if c.tool_overhead_height_m is None:
                    raise MissingCapability("overhead height is missing")
                if self.tool_lift_pose is None:
                    arm = view["robot_system"]["arms"][tool_arm]
                    tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
                    measured = robots.specs[tool_arm].base_pose_world.compose(
                        Pose(tuple(tcp[:3]), tuple(tcp[3:]))
                    )
                    self.tool_lift_pose = Pose(
                        (*measured.position_m[:2], box.position_m[2] + c.tool_overhead_height_m),
                        measured.orientation_wxyz,
                    )
                tool_tcp = self.tool_lift_pose
            elif phase in {"transit_tool", "align_tool"}:
                if c.tool_alignment_height_m is None:
                    raise MissingCapability("tool alignment calibration is missing")
                height = (
                    c.tool_overhead_height_m
                    if phase == "transit_tool"
                    else c.tool_alignment_height_m
                )
                if height is None:
                    raise MissingCapability("overhead transit calibration is missing")
                if c.tool_entry_x_box_m is None:
                    position = (
                        tool_tcp.position_m[0],
                        tool_tcp.position_m[1],
                        box.position_m[2] + height,
                    )
                else:
                    local = tool_tcp.relative_to(box)
                    position = box.compose(
                        Pose((c.tool_entry_x_box_m, local.position_m[1], height))
                    ).position_m
                if phase == "align_tool" and c.active_reach_min_world_y_m is not None:
                    position = (
                        position[0],
                        max(position[1], c.active_reach_min_world_y_m),
                        position[2],
                    )
                tool_tcp = Pose(
                    tuple(float(x) for x in position),
                    tool_tcp.orientation_wxyz
                    if c.tool_vertical
                    else c.tool_alignment_orientation_world,
                )
            elif phase == "approach_tool":
                height = c.approach_m if c.tool_approach_m is None else c.tool_approach_m
                tool_tcp = Pose(
                    tuple(p + (height if i == 2 else 0) for i, p in enumerate(tool_tcp.position_m)),
                    tool_tcp.orientation_wxyz,
                )
            width = c.tool_grasp_width_m if phase == "grasp_tool" else c.tool_open_width_m
            commands[tool_arm] = WorldCommand(tool_tcp, width)
        elif phase in {"extract", "retract_rotate", "hold"}:
            if c.retrieval_clearance_box_m is not None:
                commands[tool_arm] = self._directed_extraction(phase, view, tool_arm, robots)
                return commands
            if self.extraction_pose is None:
                measured_arm = view["robot_system"]["arms"][tool_arm]
                tcp = measured_arm.get("grasp_pose_base", measured_arm["tcp_pose_base"])
                measured = robots.specs[tool_arm].base_pose_world.compose(
                    Pose(tuple(tcp[:3]), tuple(tcp[3:]))
                )
                orientation = (
                    Pose((0, 0, 0), c.extraction_rotation_world)
                    .compose(Pose((0, 0, 0), measured.orientation_wxyz))
                    .orientation_wxyz
                )
                self.extraction_pose = Pose(
                    tuple(
                        p + c.extraction_shift_world_m[i] + (c.extraction_raise_m if i == 2 else 0)
                        for i, p in enumerate(measured.position_m)
                    ),
                    orientation,
                )
            commands[tool_arm] = WorldCommand(self.extraction_pose, c.tool_grasp_width_m)
        return commands


class ToolboxDraftExpert:
    """One observation, independent score, then at most one coordinated chunk.

    Task-local injection contracts (NOT draft APIs): prepare_motion(commands,
    policy_view, robots)->chunk; decode_receipt(raw)->ExecutionReceipt;
    controlled_stop(reason); advance_idle(). Real implementations are required
    for planning/IK, moving-arm collision checks, cancel/hold, and world clocks.
    """

    def __init__(
        self,
        task,
        adapter,
        *,
        targets,
        prepare_motion,
        decode_receipt,
        controlled_stop,
        advance_idle,
        lid_arm="left",
        tool_arm="right",
        phase_timeout_s=8.0,
        position_tolerance_m=0.008,
        orientation_tolerance_rad=0.1,
        activation_y_m=None,
        tool_alignment=False,
        tool_overhead=False,
        tool_grasp_dwell_s=0.0,
        lid_grasp_dwell_s=0.0,
    ):
        if {lid_arm, tool_arm} != {"left", "right"}:
            raise ValueError("lid and tool roles must use distinct explicit left/right arms")
        for callback in (targets, prepare_motion, decode_receipt, controlled_stop, advance_idle):
            if not callable(callback):
                raise MissingCapability(
                    "expert requires explicit planner, receipt, stop and idle-clock callbacks"
                )
        if not callable(getattr(targets, "reset", None)):
            raise MissingCapability("target generator must reset per-episode memory")
        for value in (phase_timeout_s, position_tolerance_m, orientation_tolerance_rad):
            if not is_finite_scalar(value) or value <= 0:
                raise ValueError("positive finite expert tolerances/timeouts required")
        if isinstance(targets, CalibratedToolboxTargets):
            c = targets.calibration
            if c.open_angle_rad < task.config.open_angle_min_rad:
                raise ValueError("calibrated opening cannot reach task reveal threshold")
            for arm_id, widths in (
                (lid_arm, (c.lid_open_width_m, c.lid_grasp_width_m)),
                (tool_arm, (c.tool_open_width_m, c.tool_grasp_width_m)),
            ):
                lo, hi = adapter.robots.specs[arm_id].gripper_range_m
                if any(not lo <= width <= hi for width in widths):
                    raise ValueError("calibrated width exceeds selected arm capability")
        self.task, self.adapter, self.targets = task, adapter, targets
        self.prepare_motion, self.decode_receipt = prepare_motion, decode_receipt
        self.controlled_stop, self.advance_idle = controlled_stop, advance_idle
        self.lid_arm, self.tool_arm = lid_arm, tool_arm
        self.phase_timeout_s = phase_timeout_s
        if (
            activation_y_m is not None
            and not task.config.reach_y_m[0] <= activation_y_m <= task.config.reach_y_m[1]
        ):
            raise ValueError("activation position must be within the scored reach window")
        self.activation_y_m = activation_y_m
        if not isinstance(tool_alignment, (bool, np.bool_)):
            raise ValueError("tool_alignment must be boolean")
        self.tool_alignment = tool_alignment
        if not isinstance(tool_overhead, (bool, np.bool_)) or (
            tool_overhead and not tool_alignment
        ):
            raise ValueError("overhead routing requires enabled tool alignment")
        self.tool_overhead = tool_overhead
        self.position_tolerance_m, self.orientation_tolerance_rad = (
            position_tolerance_m,
            orientation_tolerance_rad,
        )
        if not is_finite_scalar(tool_grasp_dwell_s) or tool_grasp_dwell_s < 0:
            raise ValueError("tool grasp dwell must be finite nonnegative seconds")
        self.tool_grasp_dwell_s = tool_grasp_dwell_s
        self.lid_grasp_dwell_s = lid_grasp_dwell_s
        self.reset()

    def reset(self):
        """Reset expert memory only; scene and rules use the task reset lifecycle."""
        self.phase, self.phase_since, self.last_time = "wait", None, None
        self.done, self.result, self.stop_reason = False, None, None
        self.events, self.last_commands = [], {}
        self.tool_contact_since = None
        self.targets.reset()

    def _phase(self, name, now):
        if name != self.phase:
            self.events.append(
                {"event": "phase", "from": self.phase, "to": name, "sim_time_s": now}
            )
            self.phase, self.phase_since, self.last_commands = name, now, {}

    def _stop(self, reason):
        if self.done:
            return
        self.done, self.stop_reason = True, reason
        self.events.append({"event": "stop_requested", "reason": reason})
        try:
            self.controlled_stop(reason)
        except Exception as error:
            # Report the failed stop explicitly; never assert the robot is safe.
            self.events.append(
                {"event": "stop_failed", "error": f"{type(error).__name__}: {error}"}
            )

    def _arrived(self, state, arm_id):
        if arm_id not in self.last_commands:
            return False
        measured_arm = state["robot_system"]["arms"][arm_id]
        tcp = measured_arm.get("grasp_pose_base", measured_arm["tcp_pose_base"])
        pose = self.adapter.robots.specs[arm_id].base_pose_world.compose(
            Pose(tuple(tcp[:3]), tuple(tcp[3:]))
        )
        goal = self.last_commands[arm_id].pose
        distance = np.linalg.norm(np.asarray(pose.position_m) - goal.position_m)
        angle = rotation_distance(pose.orientation_wxyz, goal.orientation_wxyz)
        return distance <= self.position_tolerance_m and angle <= self.orientation_tolerance_rad

    def tick(self):
        if self.done:
            return self.result
        try:
            state = self.adapter.observe()
            now = state["sim_time_s"]
            if self.last_time is not None and now <= self.last_time:
                raise MissingCapability("world clock must advance between expert ticks")
            self.last_time = now
            self.result = self.task.evaluate(state)
            self.events.append(
                {
                    "event": "score",
                    "sim_time_s": now,
                    "status": self.result.status.value,
                    "reason": self.result.reason,
                }
            )
            if self.result.status != TaskStatus.RUNNING:
                self._stop(f"task:{self.result.status.value}:{self.result.reason}")
                return self.result
            if self.phase_since is None:
                self.phase_since = now
            if self.phase != "wait" and now - self.phase_since >= self.phase_timeout_s:
                self._stop(f"phase_timeout:{self.phase}")
                return self.result
            m, entities, cfg = state["toolbox_measurements"], state["entities"], self.task.config
            lid_holders = holding_arms(m, "lid", cfg.finger_force_min_n)
            tool_holders = holding_arms(m, "wrench", cfg.finger_force_min_n)
            phase = self.phase
            post_lift_contact_uncertain = (
                getattr(cfg, "drop_monitor", None) is not None
                and self.task.rules.lifted
                and tool_holders != {self.tool_arm}
            )
            if phase == "grasp_tool" and tool_holders == {self.tool_arm}:
                if self.tool_contact_since is None:
                    self.tool_contact_since = now
            else:
                self.tool_contact_since = None
            if phase == "wait":
                if entities["toolbox"]["position"][1] < (
                    cfg.reach_y_m[0] if self.activation_y_m is None else self.activation_y_m
                ):
                    self.advance_idle()
                    return self.result
                self._phase("approach_lid", now)
            elif phase == "approach_lid" and self._arrived(state, self.lid_arm):
                self._phase("descend_lid", now)
            elif phase == "descend_lid" and self._arrived(state, self.lid_arm):
                self._phase("grasp_lid", now)
            elif (
                phase == "grasp_lid"
                and lid_holders == {self.lid_arm}
                and now - self.phase_since >= self.lid_grasp_dwell_s
            ):
                self._phase("open_lid", now)
            elif (
                phase == "open_lid"
                and lid_angle(entities["toolbox"], entities["lid"]) >= cfg.open_angle_min_rad
            ):
                self._phase("reveal", now)
            elif phase == "reveal" and self.task.rules.revealed and "wrench" in m["visible_tools"]:
                outside = (
                    isinstance(self.targets, CalibratedToolboxTargets)
                    and self.targets.calibration.tool_orient_position_box_m is not None
                )
                c = getattr(self.targets, "calibration", None)
                if c is not None and c.prepare_tool_orientation_world is not None:
                    # Keep measured visibility, lid angle and bilateral support.
                    # Directed reach starts now at a checked world-space limit;
                    # descent waits until the moving target reaches that limit.
                    if lid_angle(
                        entities["toolbox"], entities["lid"]
                    ) >= c.open_angle_rad - 0.02 and (
                        c.active_reach_min_world_y_m is not None
                        or c.tool_entry_min_world_y_m is None
                        or entities["toolbox"]["position"][1] >= c.tool_entry_min_world_y_m
                    ):
                        self._phase("align_tool", now)
                else:
                    self._phase(
                        "orient_tool"
                        if outside
                        else "lift_tool"
                        if self.tool_overhead
                        else "align_tool"
                        if self.tool_alignment
                        else "approach_tool",
                        now,
                    )
            elif (
                phase == "orient_tool"
                and "wrench" in m["visible_tools"]
                and self._arrived(state, self.tool_arm)
            ):
                c = self.targets.calibration
                if lid_angle(entities["toolbox"], entities["lid"]) >= c.open_angle_rad - 0.02 and (
                    c.tool_entry_min_world_y_m is None
                    or entities["toolbox"]["position"][1] >= c.tool_entry_min_world_y_m
                ):
                    self._phase("align_tool", now)
            elif phase == "lift_tool" and self._arrived(state, self.tool_arm):
                self._phase("transit_tool", now)
            elif (
                phase == "transit_tool"
                and "wrench" in m["visible_tools"]
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("align_tool", now)
            elif (
                phase == "align_tool"
                and "wrench" in m["visible_tools"]
                and self._arrived(state, self.tool_arm)
                and (
                    not isinstance(self.targets, CalibratedToolboxTargets)
                    or self.targets.aligned_visible_target(
                        policy_view(state, revealed=self.task.rules.revealed)
                    )
                )
            ):
                self._phase("approach_tool", now)
            elif (
                phase == "approach_tool"
                and "wrench" in m["visible_tools"]
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("descend_tool", now)
            elif (
                phase == "descend_tool"
                and "wrench" in m["visible_tools"]
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("grasp_tool", now)
            elif (
                phase == "grasp_tool"
                and tool_holders == {self.tool_arm}
                and now - self.tool_contact_since >= self.tool_grasp_dwell_s
            ):
                self._phase("extract", now)
            elif phase == "extract" and not post_lift_contact_uncertain:
                c = getattr(self.targets, "calibration", None)
                if c is not None and c.retrieval_clearance_box_m is not None:
                    view = policy_view(state, revealed=self.task.rules.revealed)
                    if self.targets.measured_tool_clearance(view) >= c.retrieval_clearance_box_m:
                        self._phase("retract_rotate", now)
                elif self.task.rules.extracted:
                    self._phase("hold", now)
            elif (
                phase == "retract_rotate"
                and not post_lift_contact_uncertain
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("hold", now)
            elif (
                phase == "hold"
                and not post_lift_contact_uncertain
                and self.task.rules.extraction_verified
            ):
                self._phase("clear_delivery", now)
            elif (
                phase == "clear_delivery"
                and not post_lift_contact_uncertain
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("transfer", now)
            elif (
                phase == "transfer"
                and not post_lift_contact_uncertain
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("align_delivery", now)
            elif (
                phase == "align_delivery"
                and not post_lift_contact_uncertain
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("place", now)
            elif (
                phase == "place"
                and not post_lift_contact_uncertain
                and self._arrived(state, self.tool_arm)
            ):
                self._phase("release", now)
            elif phase == "release":
                right = state["robot_system"]["arms"][self.tool_arm]
                forces = m["finger_contacts_n"][self.tool_arm]["wrench"]
                if (
                    right["gripper_width_m"] >= cfg.delivery.open_width_min_m
                    and max(forces) <= cfg.delivery.release_contact_max_n
                ):
                    self._phase("retreat", now)
            elif phase == "retreat" and self._arrived(state, self.tool_arm):
                self._phase("settle", now)
            if self.phase in {
                "open_lid",
                "reveal",
                "orient_tool",
                "lift_tool",
                "transit_tool",
                "align_tool",
                "approach_tool",
                "descend_tool",
                "grasp_tool",
                "extract",
                "retract_rotate",
                "hold",
                "clear_delivery",
                "transfer",
                "align_delivery",
                "place",
                "release",
                "retreat",
                "settle",
            } and lid_holders != {self.lid_arm}:
                self._stop("lid_contact_lost")
                return self.result
            uncertain_after_lift = (
                getattr(cfg, "drop_monitor", None) is not None
                and self.task.rules.lifted
                and tool_holders != {self.tool_arm}
                and self.phase
                in {
                    "extract",
                    "retract_rotate",
                    "hold",
                    "clear_delivery",
                    "transfer",
                    "align_delivery",
                    "place",
                }
            )
            if (
                self.phase
                in {
                    "extract",
                    "retract_rotate",
                    "hold",
                    "clear_delivery",
                    "transfer",
                    "align_delivery",
                    "place",
                }
                and tool_holders != {self.tool_arm}
                and not uncertain_after_lift
            ):
                self._stop("tool_contact_lost")
                return self.result
            view = policy_view(state, revealed=self.task.rules.revealed)
            if uncertain_after_lift and self.phase in {
                "extract",
                "retract_rotate",
                "hold",
                "clear_delivery",
                "transfer",
                "align_delivery",
                "place",
            }:
                # Do not chase a potentially free object or invent an attachment.
                # Keep the world/left lid moving; hold the right measured pose and
                # retain the interrupted path until measured grip returns or a
                # real supported drop/time limit is independently observed.
                commands = self.targets(
                    "reveal",
                    view,
                    lid_arm=self.lid_arm,
                    tool_arm=self.tool_arm,
                    robots=self.adapter.robots,
                )
                arm = state["robot_system"]["arms"][self.tool_arm]
                tcp = arm.get("grasp_pose_base", arm["tcp_pose_base"])
                pose = self.adapter.robots.specs[self.tool_arm].base_pose_world.compose(
                    Pose(tuple(tcp[:3]), tuple(tcp[3:]))
                )
                commands[self.tool_arm] = WorldCommand(
                    pose, self.targets.calibration.tool_grasp_width_m
                )
                self.events.append(
                    {
                        "event": "unconfirmed_grip_hold",
                        "sim_time_s": now,
                        "phase": self.phase,
                        "right_finger_force_n": list(
                            m["finger_contacts_n"][self.tool_arm]["wrench"]
                        ),
                    }
                )
            else:
                commands = self.targets(
                    self.phase,
                    view,
                    lid_arm=self.lid_arm,
                    tool_arm=self.tool_arm,
                    robots=self.adapter.robots,
                )
            if (
                not commands
                or set(commands) - {self.lid_arm, self.tool_arm}
                or not all(isinstance(v, WorldCommand) for v in commands.values())
            ):
                raise ValueError("target generator returned invalid explicit arm commands")
            chunk = self.prepare_motion(deepcopy(commands), deepcopy(view), self.adapter.robots)
            receipt = self.decode_receipt(self.adapter.robots.chunk_step(chunk))
            if not isinstance(receipt, ExecutionReceipt):
                raise MissingCapability("explicit resolved ExecutionReceipt decoder required")
            self.events.append(
                {
                    "event": "execution",
                    "phase": self.phase,
                    "arms": sorted(commands),
                    "status": receipt.status,
                    "received_s": receipt.received_s,
                    "started_s": receipt.started_s,
                    "finished_s": receipt.finished_s,
                    "reason": receipt.reason,
                }
            )
            if receipt.received_s < now or receipt.finished_s <= now:
                raise MissingCapability("execution receipt must use advancing simulation clock")
            if receipt.status != "completed":
                self._stop(f"execution_{receipt.status}:{receipt.reason}")
            elif not uncertain_after_lift:
                self.last_commands = commands
        except Exception as error:
            self._stop(f"{type(error).__name__}: {error}")
        return self.result

    def run(self, *, max_ticks=1000):
        if not isinstance(max_ticks, Integral) or isinstance(max_ticks, bool) or max_ticks <= 0:
            raise ValueError("max_ticks must be a positive integer")
        for _ in range(max_ticks):
            self.tick()
            if self.done:
                break
        if not self.done:
            self._stop("tick_budget_exhausted")
        return self.result
