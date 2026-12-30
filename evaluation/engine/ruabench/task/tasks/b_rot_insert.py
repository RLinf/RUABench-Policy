"""Scene prototype for a dual-arm insertion onto a powered turntable."""

from dataclasses import replace
from math import atan2, hypot, isfinite, pi, remainder

import numpy as np

from ruabench.core.config import as_float
from ruabench.env.scene.scene_types import BodyWrenchCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.domain.b_rot_insert_geometry import measure_insertion
from ruabench.task.shared.domain.rotating_insert import board_finger_forces as board_finger_forces
from ruabench.task.shared.subtask_score import measured_progress


class RotatingInsertTask(ContinuousTask):
    @staticmethod
    def run_native_expert(session, config):
        from ruabench.experts.tasks.rotating_insert import run_native_expert

        return run_native_expert(session, config)

    task_id = "B-ROT-INSERT-01"
    instruction = (
        "Use both arms to fit the board over both pins while the turntable keeps "
        "turning. Seat the board, then release it and withdraw both grippers."
    )
    config_fields = ContinuousTask.config_fields | {
        "angular_speed_rad_s",
        "angular_speed_range_rad_s",
        "board_jitter_x_m",
        "board_jitter_y_m",
        "drive_damping_nm_s",
        "drive_torque_limit_nm",
        "probe_offset_m",
        "turntable_initial_angle_range_rad",
    }

    def validate_config(self):
        super().validate_config()
        for field in ("angular_speed_rad_s", "drive_damping_nm_s", "drive_torque_limit_nm"):
            try:
                as_float(self.config.get(field), field, positive=True)
            except ValueError:
                raise ValueError(f"{field} must be positive and finite") from None
        offset = self.config.get("probe_offset_m")
        if offset is not None and (
            (
                not isinstance(offset, (int, float, np.integer, np.floating))
                or isinstance(offset, (bool, np.bool_))
            )
            or not isfinite(offset)
            or not 0 <= offset <= 0.02
        ):
            raise ValueError("probe_offset_m must be between 0 and 0.02 m")
        for field in (
            "board_jitter_x_m",
            "board_jitter_y_m",
            "turntable_initial_angle_range_rad",
            "angular_speed_range_rad_s",
        ):
            bounds = self.config.get(field)
            if bounds is None:
                continue
            if (
                len(bounds) != 2
                or any(
                    (
                        not isinstance(v, (int, float, np.integer, np.floating))
                        or isinstance(v, (bool, np.bool_))
                    )
                    or not isfinite(v)
                    for v in bounds
                )
                or float(bounds[0]) > float(bounds[1])
            ):
                raise ValueError(f"{field} must be a 2-element ordered finite range")
            if field == "angular_speed_range_rad_s" and float(bounds[0]) <= 0:
                raise ValueError("angular_speed_range_rad_s lower bound must be positive")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._angular_speed_rad_s = float(self.config.angular_speed_rad_s)
        offset = self.config.get("probe_offset_m")
        if offset is not None:
            turntable = next(e for e in self.definitions if e.entity_id == "turntable")
            x, y, z = turntable.position
            # The board starts above the pin tips and falls under gravity. Both
            # probes are diagnostic resets, independent of the two robot arms.
            position = (x, y + offset, z + 0.047)
            self.definitions = tuple(
                replace(
                    entity,
                    position=position,
                    parameters={**entity.parameters, "initial_orientation_wxyz": (1, 0, 0, 0)},
                )
                if entity.entity_id == "board"
                else replace(entity, parameters={**entity.parameters, "initial_angle_rad": 0})
                if entity.entity_id == "turntable"
                else entity
                for entity in self.definitions
            )
            self.origins["board"] = position
            self.sampled["probe_offset_m"] = offset
            return

        jx = self.config.get("board_jitter_x_m")
        jy = self.config.get("board_jitter_y_m")
        dx = float(self.rng.uniform(float(jx[0]), float(jx[1]))) if jx is not None else 0.0
        dy = float(self.rng.uniform(float(jy[0]), float(jy[1]))) if jy is not None else 0.0
        angle_range = self.config.get("turntable_initial_angle_range_rad")
        init_angle = (
            float(self.rng.uniform(float(angle_range[0]), float(angle_range[1])))
            if angle_range is not None
            else None
        )
        speed_range = self.config.get("angular_speed_range_rad_s")
        if speed_range is not None:
            self._angular_speed_rad_s = float(
                self.rng.uniform(float(speed_range[0]), float(speed_range[1]))
            )

        updated = []
        for entity in self.definitions:
            if entity.entity_id in {"board", "board_rest"} and (dx != 0.0 or dy != 0.0):
                pos = (
                    float(entity.position[0]) + dx,
                    float(entity.position[1]) + dy,
                    float(entity.position[2]),
                )
                entity = replace(entity, position=pos)
                self.origins[entity.entity_id] = pos
            elif entity.entity_id == "turntable" and init_angle is not None:
                entity = replace(
                    entity,
                    parameters={**entity.parameters, "initial_angle_rad": init_angle},
                )
            updated.append(entity)
        self.definitions = tuple(updated)
        self.sampled["board_offset_xy_m"] = [round(dx, 5), round(dy, 5)]
        if init_angle is not None:
            self.sampled["turntable_initial_angle_rad"] = round(init_angle, 5)
        self.sampled["angular_speed_rad_s"] = round(self._angular_speed_rad_s, 5)

    def reset_state(self):
        self.dual_grasp_since = None
        self.dual_grasped_in_air = False
        self.seated_while_held = False
        self.speed_violation_since = None

    def update(self, state, dt):
        plate = state["entities"]["board"]
        disk = state["entities"]["turntable"]
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        speed = disk["angular_velocity_rad_s"]
        limit = self.config.drive_torque_limit_nm
        requested = self.config.drive_damping_nm_s * (target - speed)
        torque = max(-limit, min(limit, requested))
        plate_yaw = atan2(plate["rotation"][1][0], plate["rotation"][0][0])
        plate_z_extent = sum(abs(r) * h for r, h in zip(plate["rotation"][2], plate["half_size"]))
        self.process = {
            "target_angular_speed_rad_s": target,
            "actual_angular_speed_rad_s": speed,
            "angle_rad": disk["angle_rad"],
            "commanded_external_torque_nm": torque,
            "board_bottom_above_disk_m": plate["position"][2] - plate_z_extent - disk["floor_z"],
            "board_center_offset_m": hypot(
                plate["position"][0] - disk["position"][0],
                plate["position"][1] - disk["position"][1],
            ),
            "board_angular_speed_rad_s": plate["angular_velocity"][2],
            "board_yaw_relative_to_disk_rad": remainder(plate_yaw - disk["angle_rad"], pi),
            "board_support_from_disk_n": (plate.get("support_contact_n") or {}).get(
                "turntable", 0.0
            ),
        }
        return (BodyWrenchCommand("turntable", torque_nm=(0, 0, torque)),)

    def step_substep_forces(self, scene, dt):
        disk = scene.get("turntable")
        _, speed, _, _ = disk.read_substep_hinge(dt)
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        limit = self.config.drive_torque_limit_nm
        torque = max(-limit, min(limit, self.config.drive_damping_nm_s * (target - speed)))
        disk.apply_wrench((0.0, 0.0, 0.0), (0.0, 0.0, float(torque)))

    def step_substep_events(self, scene, dt, sim_time_s):
        """Latch dual-grasp lift and brief seated-while-held windows at 200Hz."""
        if self.config.get("probe_offset_m") is not None or self.seated_while_held:
            return
        board_obj = scene.get("board")
        arm_forces = (
            board_obj.read_substep_arm_contact_forces()
            if hasattr(board_obj, "read_substep_arm_contact_forces")
            else {}
        )
        forces = tuple(
            arm_forces.get(arm, {}).get(finger, 0.0)
            for arm in ("left", "right")
            for finger in ("left_finger_n", "right_finger_n")
        )
        both_holding = min(forces) >= 0.13
        if not both_holding:
            self.dual_grasp_since = None
            return

        board_pos, _, board_rot, board_vel, board_ang = board_obj.read_substep_kinematics(dt)
        half_size = getattr(board_obj, "_cached_half_size", None)
        if half_size is None:
            half_size = board_obj.spec.parameters["half_size"]

        if not self.dual_grasped_in_air:
            rest_obj = scene.get("board_rest")
            if hasattr(rest_obj, "spec"):
                rest_top = rest_obj.spec.position[2] + rest_obj.spec.parameters.get(
                    "support_height_m", 0.0
                )
            else:
                rest_top = rest_obj.get_state()["floor_z"]
            plate_z_extent = sum(abs(r) * h for r, h in zip(board_rot[2], half_size))
            above_rest = board_pos[2] - plate_z_extent - rest_top > 0.012
            rest_support = (
                board_obj.read_substep_support_contact("board_rest")
                if hasattr(board_obj, "read_substep_support_contact")
                else 0.0
            )
            if above_rest and rest_support < 0.08:
                if self.dual_grasp_since is None:
                    self.dual_grasp_since = sim_time_s
                self.dual_grasped_in_air |= sim_time_s - self.dual_grasp_since >= 0.12
            else:
                self.dual_grasp_since = None

        if not self.dual_grasped_in_air:
            return

        support = (
            board_obj.read_substep_support_contact("turntable")
            if hasattr(board_obj, "read_substep_support_contact")
            else 0.0
        )
        if support <= 0.35:
            return

        disk_obj = scene.get("turntable")
        disk_pos, _, disk_rot, disk_vel, disk_ang = disk_obj.read_substep_kinematics(dt)
        plate_state = {
            "position": board_pos,
            "rotation": board_rot,
            "half_size": half_size,
            "velocity": board_vel,
            "angular_velocity": board_ang,
        }
        disk_state = {
            "position": disk_pos,
            "rotation": disk_rot,
            "velocity": disk_vel,
            "angular_velocity": disk_ang,
        }
        if measure_insertion(plate_state, disk_state).geometrically_seated:
            self.seated_while_held = True

    def subtask_progress(self, state, result):
        return {
            "bimanual_lift": (30, self.dual_grasped_in_air),
            "seated_while_held": (40, self.seated_while_held),
            "released_on_turntable": (
                20,
                self.since is not None and result.status != TaskStatus.FAILURE,
            ),
        }

    @measured_progress
    def evaluate(self, state):
        metrics = self.process.copy()
        if self.config.get("probe_offset_m") is not None:
            return TaskResult(TaskStatus.RUNNING, "", metrics)
        plate = state["entities"]["board"]
        disk = state["entities"]["turntable"]
        now = state["sim_time_s"]
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        if now > 0.4 and disk["angular_velocity_rad_s"] < 0.20 * target:
            if self.speed_violation_since is None:
                self.speed_violation_since = now
            if now - self.speed_violation_since > 1.8:
                return TaskResult(TaskStatus.FAILURE, "turntable_speed_lost", metrics)
        else:
            self.speed_violation_since = None
        if plate["position"][2] < 0.77:
            return TaskResult(TaskStatus.FAILURE, "board_dropped", metrics)

        forces = board_finger_forces(plate)
        both_holding = max(forces[0], forces[1]) >= 0.08 and max(forces[2], forces[3]) >= 0.08
        plate_z_extent = sum(abs(r) * h for r, h in zip(plate["rotation"][2], plate["half_size"]))
        rest_top = state["entities"]["board_rest"]["floor_z"]
        supports = plate.get("support_contact_n", {})
        above_rest = plate["position"][2] - plate_z_extent - rest_top > 0.010
        if both_holding and above_rest and supports.get("board_rest", 0.0) < 0.12:
            if self.dual_grasp_since is None:
                self.dual_grasp_since = now
            self.dual_grasped_in_air |= now - self.dual_grasp_since >= 0.08
        else:
            self.dual_grasp_since = None
        metrics["dual_grasped_in_air"] = float(self.dual_grasped_in_air)
        geometry = measure_insertion(
            plate,
            disk,
            geometric_tolerance_m=0.002,
            seat_tolerance_m=0.005,
            tilt_tolerance_rad=0.12,
        )
        metrics.update(geometry.as_metrics())
        support = supports.get("turntable", 0.0)
        self.seated_while_held |= (
            self.dual_grasped_in_air and geometry.geometrically_seated and support > 0.20
        )
        metrics["seated_while_held"] = float(self.seated_while_held)
        robots = state["robots"]
        clear = max(forces) < 0.08 and all(
            arm in robots
            and (
                robots[arm]["finger_mid_position"][2] > plate["position"][2] + 0.040
                or hypot(
                    robots[arm]["finger_mid_position"][0] - plate["position"][0],
                    robots[arm]["finger_mid_position"][1] - plate["position"][1],
                )
                > 0.16
            )
            for arm in ("left", "right")
        )
        ready = (
            self.seated_while_held
            and geometry.geometrically_seated
            and clear
            and support > 0.20
            and geometry.relative_linear_speed_m_s < 0.025
            and geometry.relative_angular_speed_rad_s < 0.45 * target
            and abs(disk["angular_velocity_rad_s"] - target) <= 0.45 * target
        )
        return self.held_success(state, ready, "both_pins_seated_released_and_rotating", metrics)
