"""Rescue both parcels in the original workcell while the other arm closes the faucet."""

from dataclasses import replace
from math import isfinite

import numpy as np

from ruabench.core.config import as_vec3
from ruabench.task.base import copy_state_fields
from ruabench.task.shared.placement import BOX_EDGES, footprint_intersects_disc
from ruabench.task.shared.task_families.d_leak.d_leak_02 import FaucetLeakModel, FaucetLeakTask

_BOX_EDGE_INDICES = tuple(map(tuple, BOX_EDGES.tolist()))


class DualFaucetLeakModel(FaucetLeakModel):
    _copy_process_state = staticmethod(copy_state_fields)

    def _pool_footprint(self, vertices, low, high):
        array = np.asarray(vertices)
        if array.shape != (8, 3) or array.dtype != np.float64:
            return super()._pool_footprint(array, low, high)
        corners = array.tolist()
        if not all(isfinite(x) and isfinite(y) and isfinite(z) for x, y, z in corners):
            return np.empty((0, 3))
        # Keep the same corner and edge order, and the same strict crossing
        # checks as the general clipper. Small boxes avoid masked array copies.
        clipped = [corner for corner in corners if low <= corner[2] <= high]
        for plane in (low, high):
            if not isfinite(plane):
                continue
            for first, second in _BOX_EDGE_INDICES:
                ax, ay, az = corners[first]
                bx, by, bz = corners[second]
                if az < plane < bz or bz < plane < az:
                    t = (plane - az) / (bz - az)
                    clipped.append((ax + t * (bx - ax), ay + t * (by - ay), az + t * (bz - az)))
        return np.asarray(clipped, dtype=np.float64).reshape(-1, 3)

    def _pool_contact(self, origin_xy, footprint):
        return footprint_intersects_disc(origin_xy, footprint, self.radius)


class DualFaucetLeakTask(FaucetLeakTask):
    task_id = "D-LEAK-02-DUAL"
    _model_type = DualFaucetLeakModel
    _reuse_water_check = True
    background_clutter_reference_id = "D-LEAK-02"
    subtask_points = {"parcel0_delivered_dry": 30, "parcel1_delivered_dry": 30, "valve_closed": 30}
    instruction = (
        "Close the running faucet with one arm while the other moves the dry parcels "
        "onto their matching pads. Keep both parcels clear of the water."
    )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        layout = self.sampled.get("leak_layout")
        if layout and not self._uses_panda():
            is_left = layout["station"] == "screen_left"
            shift_x = -0.06
            shift_y = -0.05 if is_left else 0.10
            shifted = {"valve", *self.config.work_ids}
            dest_dx = 0.30
            dest_dy = 0.10 if is_left else -0.10
            dest_ids = set(self.config.destination_ids)
            work_ids = set(self.config.work_ids)
            self.definitions = tuple(
                replace(
                    entity,
                    position=(
                        entity.position[0] + shift_x,
                        entity.position[1] + shift_y,
                        entity.position[2],
                    ),
                    parameters={
                        **entity.parameters,
                        "grasp_offset_m": 0.0,
                        "place_offset_m": float(entity.parameters["half_size"][2]),
                    }
                    if entity.entity_id in work_ids
                    else entity.parameters,
                )
                if entity.entity_id in shifted
                else replace(
                    entity,
                    position=(
                        entity.position[0] + dest_dx,
                        entity.position[1] + dest_dy,
                        entity.position[2],
                    ),
                )
                if entity.entity_id in dest_ids
                else entity
                for entity in self.definitions
            )
            layout["station_delta_y_m"] = float(layout["station_delta_y_m"]) + shift_y
            x, y, z = as_vec3(layout["flow_origin_m"], "flow_origin_m")
            layout["flow_origin_m"] = [x + shift_x, y + shift_y, z]
            for name in shifted:
                pos = layout["positions_m"][name]
                layout["positions_m"][name] = [pos[0] + shift_x, pos[1] + shift_y, pos[2]]
            for name in dest_ids:
                pos = layout["positions_m"][name]
                layout["positions_m"][name] = [pos[0] + dest_dx, pos[1] + dest_dy, pos[2]]
            from omegaconf import read_write

            with read_write(self.config):
                self.config.flow_origin_m = layout["flow_origin_m"]
        faucet_arm = self.faucet_arm()
        rescue_arm = "right" if faucet_arm == "left" else "left"
        roles = {
            self.config.valve_id: faucet_arm,
            **dict.fromkeys(self.config.work_ids, rescue_arm),
        }
        self.definitions = tuple(
            replace(
                entity,
                parameters={
                    **entity.parameters,
                    "grasp_arm_id": roles[entity.entity_id],
                    "grasp_arm_ids": ["left", "right"],
                },
            )
            if entity.entity_id in roles
            else entity
            for entity in self.definitions
        )

    def _uses_panda(self):
        anchors = (self.config.get("leak_layout") or {}).get("station_y_m") or [-0.28, 0.18]
        return float(anchors[0]) > -0.30

    def faucet_arm(self):
        return "left" if self.sampled["leak_layout"]["station"] == "screen_left" else "right"

    def expert_targets(self, selector, state, completed, context):
        if selector in {"aligned_leak_left", "aligned_leak_right"}:
            if completed or selector != f"aligned_leak_{self.faucet_arm()}":
                return [], True
            layout = self.sampled["leak_layout"]
            near, far = layout["near_parcel_id"], layout["far_parcel_id"]
            pads = dict(zip(self.config.work_ids, self.config.destination_ids, strict=True))
            return [
                dict(
                    key="close_and_rescue",
                    near=near,
                    far=far,
                    near_pad=pads[near],
                    far_pad=pads[far],
                )
            ], True
        return super().expert_targets(selector, state, completed, context)

    def _is_arx5(self, step, state):
        robots = state.get("robots") or {}
        robot_id = step.get("robot_id")
        robot = robots.get(robot_id) if robot_id in robots else state.get("robot")
        if robot is None and robots:
            robot = next(iter(robots.values()))
        return (robot or {}).get("tool_frame") == "link6"

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        skill = step.get("skill")
        is_arx5 = self._is_arx5(step, state)
        if skill == "turn_handle":
            if is_arx5:
                settings = dict(step.get("settings") or {})
                settings["grasp_orientation_wxyz"] = [
                    0.8630690252629716,
                    0.3213938048432697,
                    -0.2202814155764322,
                    -0.3213938048432697,
                ]
                settings["grasp_height_offset_m"] = 0.0
                settings["grasp_local_offset_m"] = [-0.09083, -0.002191, -0.02219]
                settings["world_approach_offset_m"] = [-0.03, 0.03, 0.03]
                settings["retreat_xy_m"] = [-0.15, -0.40]
                settings["retreat_height_m"] = 1.12
                return {**step, "settings": settings}
            return step
        if skill not in {"grasp", "place"} or step.get("object_id") not in self.config.work_ids:
            return step
        settings = dict(step["settings"])
        if is_arx5:
            from math import radians

            from scipy.spatial.transform import Rotation

            q_xyzw = Rotation.from_euler("ZY", [radians(-5.0), radians(38.0)]).as_quat()
            settings["grasp_orientation_wxyz"] = [
                float(q_xyzw[3]),
                float(q_xyzw[0]),
                float(q_xyzw[1]),
                float(q_xyzw[2]),
            ]
            settings["grasp_tool_offset_m"] = [-0.07343, 0.0, 0.0]
            settings["pre_grasp_waypoints_m"] = []
            if skill == "grasp":
                settings["approach_clearance_m"] = 0.080
                settings["grasp_clearance_m"] = 0.020 if step.get("object_id") == "work0" else 0.006
            elif skill == "place":
                settings.setdefault("retreat_with_release_orientation", True)
                settings["align_held_object"] = True
                settings["hold_grasp_orientation"] = True
                settings["retreat_offset_xy_m"] = [-0.08, 0.0]
                contacts = list(step.get("contacts") or [])
                contacts.append([step["object_id"], ["link6", "link7", "link8"]])
                step = {**step, "contacts": contacts}
        if skill == "grasp":
            settings["close_duration_s"] = 0.30
        # For the near parcel, approach and lift without the long single-arm
        # detour around the faucet. Keep the original far-slot clearance.
        layout = self.sampled["leak_layout"]
        if step["skill"] == "place" and layout["station"] == "screen_left":
            settings["continuous_placement"] = True
            settings["held_settle_error_rad"] = 0.018
            settings["pickup_retreat_height_m"] = settings["transport_height_m"]
        if step["skill"] == "grasp" and layout["station"] == "screen_left":
            settings["continuous_pickup"] = True
            settings["lift_after_grasp"] = False
        if step["object_id"] == layout["near_parcel_id"]:
            parcel = state["entities"][step["object_id"]]
            settings["pre_grasp_waypoints_m"] = []
            settings["approach_clearance_m"] = 0.080
            settings["lift_offset_xy_m"] = [-0.06, 0.03 if parcel["position"][1] < 0 else -0.03]
        return {**step, "settings": settings}

    def _get_fast_leak_cfg(self):
        base = super()._get_fast_leak_cfg()
        return (*base[:-1], max(float(base[-1]), 0.06))

    def evaluate(self, state):
        return super().evaluate(state)
