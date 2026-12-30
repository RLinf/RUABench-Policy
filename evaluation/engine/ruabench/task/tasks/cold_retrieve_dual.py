"""Open the cabinet from the right and retrieve the drink from the left."""

from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, dist, isfinite, radians, sin, sqrt

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import Pose
from ruabench.env.planner.geometry import rotation_distance
from ruabench.task.base import BaseTask, TaskStatus
from ruabench.task.shared.cumulative_score import CumulativeSubtaskScore
from ruabench.task.shared.task_families.tabletop_food.storage import ColdRetrieveTaskBase

_ARX5_CABINET_HALF_YAW = radians(-7.0) / 2
_ARX5_CABINET_POSE = Pose(
    (0.129, 0.522, 0.855),
    (cos(_ARX5_CABINET_HALF_YAW), 0.0, 0.0, sin(_ARX5_CABINET_HALF_YAW)),
)
_ARX5_HINGE_OFFSET_M = (-0.204, -0.159, 0.200)
_ARX5_OPEN_ANGLE_RAD = 1.766
_ARX5_DELIVERY_POS = (0.205, -0.050, 0.800)
_ARX5_DELIVERY_APPROACH_M = (0.220, 0.010, 1.050)
_ARX5_GRASP_AXIAL_OFFSET_M = -0.075


class ColdRetrieveDualTask(CumulativeSubtaskScore, ColdRetrieveTaskBase):
    task_id = "COLD-RETRIEVE-DUAL-01"
    evaluate = BaseTask.evaluate
    subtask_weights = {"r1": 10, "r2": 25, "r3": 30, "r4": 15, "r5": 10, "native": 10}
    instruction = (
        "Open the cabinet with the right arm and take the drink with the left. "
        "Close the door while placing the drink on the delivery mat, before the food warms."
    )
    config_fields = ColdRetrieveTaskBase.config_fields | {
        "door_robot_id",
        "retrieve_robot_id",
        "door_access_angle_rad",
        "cabinet_food_rotation_rad",
        "decoy_reference_cabinet_y_offset_m",
    }

    def _is_arx5_config(self):
        return any(
            e.get("role") == "robot" and e.get("position", (-1.0,))[0] > -0.45
            for e in self.config.entities
        )

    @staticmethod
    def _arx5_door_orientation():
        # Hinge-relative Rz(34 deg) Ry(19 deg) Rx(-36 deg).
        return [0.88211493, -0.33735509, 0.06100202, 0.32302251]

    @staticmethod
    def _arx5_food_orientation(cabinet):
        rot = cabinet["rotation"]
        hy = 0.5 * (atan2(rot[1][1], rot[0][1]) - radians(6.0))
        return [cos(hy), 0.0, 0.0, sin(hy)]

    def sample_episode(self, seed):
        self._arx5_layout = self._is_arx5_config()
        if self._arx5_layout and not getattr(self, "_arx5_config_adapted", False):
            from omegaconf import OmegaConf

            # Clone the read-only OmegaConf config for ARX5 while leaving dual_panda untouched.
            raw = OmegaConf.to_container(self.config, resolve=True)
            for entity in raw.get("entities", ()):
                eid = entity.get("entity_id")
                if eid == "cabinet":
                    entity["position"] = list(_ARX5_CABINET_POSE.position_m)
                    entity.setdefault("parameters", {})["initial_orientation_wxyz"] = list(
                        _ARX5_CABINET_POSE.orientation_wxyz
                    )
                elif eid == "cold_door":
                    entity["position"] = list(_ARX5_CABINET_POSE.apply(_ARX5_HINGE_OFFSET_M))
                    entity.setdefault("parameters", {})["initial_orientation_wxyz"] = list(
                        _ARX5_CABINET_POSE.orientation_wxyz
                    )
                elif eid == "delivery":
                    entity["position"] = list(_ARX5_DELIVERY_POS)
            raw["decoy_reference_cabinet_y_offset_m"] = -0.1
            raw["delivery_jitter_m"] = [0.04, 0.04]
            raw["cabinet_jitter_m"] = [0.0, 0.0]
            raw["target_slot_ids"] = [1]
            # Keep the front-center drink inside the overlap of reach and door clearance.
            target_x_ranges = raw.get("target_slot_x_ranges_m")
            if target_x_ranges is not None:
                target_x_ranges[1] = [-0.008, 0.003]
            if (
                isinstance(raw.get("food_slot_depth_ranges_m"), list)
                and len(raw["food_slot_depth_ranges_m"]) >= 2
            ):
                raw["food_slot_depth_ranges_m"][1] = [0.028, 0.042]
            for choice in (raw.get("asset_pool") or {}).get("cabinet", {}).values():
                if isinstance(choice, dict):
                    cp = choice.get("parameters") or {}
                    if (
                        isinstance(cp.get("food_slot_depth_ranges_m"), list)
                        and len(cp["food_slot_depth_ranges_m"]) >= 2
                    ):
                        cp["food_slot_depth_ranges_m"][1] = [0.028, 0.042]
                    if "target_slot_ids" in cp:
                        cp["target_slot_ids"] = [1]
            dl = raw.get("decoy_layout")
            if isinstance(dl, dict):
                dl["x_bounds_m"] = [0.06, 0.34]
                dl["y_bounds_m"] = [-0.85, 0.25]
                dl["central_x_bounds_m"] = [0.06, 0.22]
                dl["central_y_bounds_m"] = [-0.28, 0.04]
            cfg = OmegaConf.create(raw)
            OmegaConf.set_readonly(cfg, True)
            self.config = cfg
            self._arx5_config_adapted = True
        super().sample_episode(seed)
        door_arm = self.config.door_robot_id
        retrieve_arm = self.config.retrieve_robot_id
        roles = {
            self.config.target_id: retrieve_arm,
            **dict.fromkeys(self.config.door_ids, door_arm),
        }
        yaw = -self.config.cabinet_food_rotation_rad
        inverse_turn = (cos(yaw / 2), 0, 0, sin(yaw / 2))
        entities = []
        for entity in self.definitions:
            params = dict(entity.parameters)
            if entity.entity_id in roles:
                params.update(
                    grasp_arm_id=roles[entity.entity_id],
                    grasp_arm_ids=[door_arm, retrieve_arm],
                )
            if entity.entity_id == "thermal_display":
                # Lift the display with the cabinet, retaining the original
                # camera-facing orientation of the temperature readout.
                params["initial_orientation_wxyz"] = multiply(
                    inverse_turn, params["initial_orientation_wxyz"]
                )
            entities.append(replace(entity, parameters=params))
        self.definitions = tuple(entities)

    def validate_config(self):
        super().validate_config()
        roles = {self.config.door_robot_id, self.config.retrieve_robot_id}
        if len(roles) != 2 or roles != {e.entity_id for e in self.definitions if e.role == "robot"}:
            raise ValueError("cold retrieval requires two independently assigned arms")
        angle = self.config.door_access_angle_rad
        if not isfinite(angle) or not self.config.door_closed_angle_rad < angle < 1.92:
            raise ValueError(
                "door access angle must be between the closed threshold and hinge limit"
            )

    def reset_state(self):
        super().reset_state()
        self.opened = False
        self.retrieved = False
        self.reset_scores()
        self.started_closed = False
        self.picked_inside = False
        self.cooperation = dict(
            door_opened_by_door_arm=False,
            bottle_retrieved_by_retrieve_arm=False,
            door_closed_by_door_arm=False,
        )

    @staticmethod
    def _held_by(entity, arm):
        return set(grasping_arm_ids(entity)) == {arm}

    def update(self, state, dt):
        self.opened = getattr(self, "opened", False) or self.doors_open(state)
        self.retrieved = getattr(self, "retrieved", False) or not self.in_cabinet(
            state, self.config.target_id
        )
        commands = super().update(state, dt)
        door = state["entities"][self.config.door_ids[0]]
        bottle = state["entities"][self.config.target_id]
        right_holds_door = self._held_by(door, self.config.door_robot_id)
        left_holds_bottle = self._held_by(bottle, self.config.retrieve_robot_id)
        angle = abs(door["angle_rad"])
        inside = self.in_cabinet(state, self.config.target_id)
        self.started_closed |= angle <= self.config.door_closed_angle_rad
        if self.started_closed and right_holds_door and angle >= self.config.door_access_angle_rad:
            self.cooperation["door_opened_by_door_arm"] = True
        if self.cooperation["door_opened_by_door_arm"] and left_holds_bottle:
            self.picked_inside |= inside
            self.cooperation["bottle_retrieved_by_retrieve_arm"] |= (
                self.picked_inside and not inside
            )
        if self.cooperation["bottle_retrieved_by_retrieve_arm"] and right_holds_door:
            self.cooperation["door_closed_by_door_arm"] |= (
                angle <= self.config.door_closed_angle_rad
            )
        return commands

    @staticmethod
    def expert_sequence(specification, task):
        from ruabench.experts.sequence import SkillSequence

        if not task._arx5_layout:
            return SkillSequence(specification, task=task)

        specification = deepcopy(specification)
        for stage in specification["steps"]:
            retrieve = stage.get("arms", {}).get(task.config.retrieve_robot_id)
            if retrieve is None:
                continue
            steps = retrieve["steps"]
            for index, step in enumerate(steps):
                if step.get("skill") != "place" or step.get("object_id") != task.config.target_id:
                    continue
                held_move = {
                    "skill": "move_object",
                    "object_id": step["object_id"],
                    "keep_orientation": True,
                    "gripper_closing_effort_n": step["settings"]["gripper_closing_effort_n"],
                    "timeout_s": step["timeout_s"],
                }
                steps[index:index] = [
                    {
                        **held_move,
                        "target_query": "arx5_pickup_lift",
                        "linear_axis": "z",
                        "contacts": [["cabinet", ["held_object"]]],
                    },
                    {**held_move, "target_query": "arx5_pickup_exit"},
                    {**held_move, "target_query": "arx5_delivery_approach"},
                ]
                break
        return SkillSequence(specification, task=task)

    def expert_step(self, step, state):
        robot = state["robot"]
        if robot.get("tool_frame") == "link6":
            skill = step.get("skill")
            if skill == "turn_handle":
                settings = dict(step.get("settings") or {})
                settings["grasp_frame"] = "hinge"
                settings["grasp_orientation_wxyz"] = self._arx5_door_orientation()
                # Seat the vertical bar farther inside and between the pads.
                settings["grasp_local_offset_m"] = [-0.062, -0.003, 0.0]
                settings["grasp_height_offset_m"] = 0.0
                settings["gripper_open_width_m"] = 0.062
                settings["approach_height_m"] = 1.060
                # Approach along the horizontal projection of the tool's forward axis.
                settings["world_approach_offset_m"] = [-0.055, -0.028, 0.0]
                settings["retreat_height_m"] = 1.14
                settings["descent_tolerance_m"] = 0.006
                settings["close_duration_s"] = 0.60
                angle_rad = step.get("angle_rad", 0.0)
                opening = angle_rad > 0.1
                # The door is fixed at the start of each collision-checked segment.
                # Opening uses 0.088 rad (~82s); closing uses 0.016 rad (>=0.015 min) so
                # CuRobo's _checked_reverse_hinge_arc validates in ~1.5s without re-planning.
                settings["angular_step_rad"] = 0.088 if opening else 0.016
                settings["turn_orientation_path_tolerance_rad"] = 0.20
                settings["continuous_turn_speed_rad_s"] = 0.18 if opening else 0.24
                settings["direct_approach"] = False
                extra = {}
                if angle_rad > 1.70:
                    angle_rad = _ARX5_OPEN_ANGLE_RAD
                    settings["angular_tolerance_rad"] = 0.012
                else:
                    settings["angular_tolerance_rad"] = 0.004
                if step.get("continue_grasp"):
                    extra["contacts"] = [[step["target_id"], ["link7", "link8"]]]
                else:
                    extra["contacts"] = [[step["target_id"], ["link7", "link8"]]]
                step = {**step, "angle_rad": angle_rad, "settings": settings, **extra}
            elif skill == "grasp" and step.get("object_id") == self.config.target_id:
                cabinet = state["entities"]["cabinet"]
                bottle = state["entities"][self.config.target_id]
                ori = self._arx5_food_orientation(cabinet)
                f0 = bottle["position"]
                grip = bottle.get("grasp_position", f0)
                settings = dict(step.get("settings") or {})
                settings["grasp_orientation_wxyz"] = ori
                settings["follow_object_yaw"] = False
                settings["world_grasp_offset_m"] = [
                    f0[0] - grip[0],
                    f0[1] - grip[1],
                    f0[2] + 0.020 - grip[2],
                ]
                settings["grasp_tool_offset_m"] = [_ARX5_GRASP_AXIAL_OFFSET_M, 0.0, 0.0]
                settings["pre_grasp_width_m"] = 0.080
                settings["approach_clearance_m"] = 0.005
                settings["held_time_scale"] = 1.0
                hy0 = radians(22.5)
                ori_stage = [cos(hy0), 0.0, 0.0, sin(hy0)]
                hy1 = radians(37.5)
                ori_stand = [cos(hy1), 0.0, 0.0, sin(hy1)]
                via = [
                    {"position_m": [0.12, -0.02, 1.05], "orientation_wxyz": ori_stage},
                    {"target_query": "dual_pickup_standoff", "orientation_wxyz": ori_stand},
                    {"target_query": "dual_pickup_mouth", "orientation_wxyz": ori},
                ]
                return {**step, "settings": settings, "via": via}
            elif skill == "move_object" and step.get("target_query") in {
                "arx5_pickup_lift",
                "arx5_pickup_exit",
                "arx5_delivery_approach",
            }:
                # Fix the target at step entry so feedback measures against the same goal.
                move = dict(step)
                query = move.pop("target_query")
                bottle = state["entities"][step["object_id"]]
                x, y, z = bottle["position"]
                if query == "arx5_pickup_lift":
                    return {**move, "position_m": [x, y, z + 0.008]}
                if query == "arx5_delivery_approach":
                    # Move outboard before moving toward the mat as the door closes.
                    approach_x, _, approach_z = _ARX5_DELIVERY_APPROACH_M
                    orientation = list(bottle["orientation_wxyz"])
                    return {
                        **move,
                        "via": [
                            {"position_m": [approach_x, y, z], "orientation_wxyz": orientation},
                            {
                                "position_m": [approach_x, y, approach_z],
                                "orientation_wxyz": orientation,
                            },
                        ],
                        "position_m": list(_ARX5_DELIVERY_APPROACH_M),
                    }
                rot = state["entities"]["cabinet"]["rotation"]
                dx, dy = -0.24 * rot[0][1], -0.24 * rot[1][1]
                return {
                    **move,
                    "via": [
                        {
                            "position_m": [x + dx / 2, y + dy / 2, z],
                            "orientation_wxyz": list(bottle["orientation_wxyz"]),
                        },
                    ],
                    "position_m": [x + dx, y + dy, z],
                }
            elif skill == "place" and step.get("object_id") == self.config.target_id:
                settings = dict(step.get("settings") or {})
                hy, hp = radians(15.0), radians(5.0)
                place_ori = list(
                    multiply((cos(hy), 0.0, 0.0, sin(hy)), (cos(hp), 0.0, sin(hp), 0.0))
                )
                settings["hold_grasp_orientation"] = False
                settings["grasp_orientation_wxyz"] = place_ori
                settings["grasp_tool_offset_m"] = [-0.080, 0.0, 0.0]
                settings["placement_yaw_rad"] = -0.95
                settings["placement_clearance_m"] = 0.004
                settings["release_on_support"] = False
                settings["stop_on_support"] = False
                settings["release_retract_world_z"] = True
                settings["world_release_retract_offset_m"] = [0.0, 0.0, 0.12]
                settings["pickup_retreat_height_m"] = None
                settings["transport_height_m"] = 1.050
                settings["retreat_height_m"] = 1.06
                settings["held_time_scale"] = 1.0
                settings["retreat_with_release_orientation"] = True
                contacts = list(step.get("contacts") or [])
                contacts.extend(
                    [
                        ["delivery", ["held_object", "link7", "link8"]],
                        ["fixture:table_slab", ["held_object", "link7", "link8"]],
                    ]
                )
                return {**step, "settings": settings, "contacts": contacts}
            return step
        if hasattr(ColdRetrieveTaskBase, "expert_step"):
            return super().expert_step(step, state)
        return step

    def expert_target(self, name, state, context, step):
        if name in {
            "dual_pickup_overhead",
            "dual_pickup_mouth_height",
            "dual_pickup_standoff",
            "dual_pickup_mouth",
        }:
            cabinet = state["entities"]["cabinet"]
            bottle = state["entities"][self.config.target_id]
            grip = bottle.get("grasp_position", bottle["position"])
            rot = cabinet["rotation"]
            if state["robot"].get("tool_frame") == "link6":
                f0 = bottle["position"]
                pull = 0.075 if name == "dual_pickup_mouth" else 0.150
                offset = Pose((0.0, 0.0, 0.0), self._arx5_food_orientation(cabinet)).apply(
                    (_ARX5_GRASP_AXIAL_OFFSET_M, 0.0, 0.0)
                )
                return [
                    f0[0] + offset[0] - pull * rot[0][1],
                    f0[1] + offset[1] - pull * rot[1][1],
                    f0[2] + 0.020,
                ]
            # Lower in the opening away from the hinge and the held door
            # before aligning with the individual bottle slot.
            height = {
                "dual_pickup_overhead": 1.35,
                "dual_pickup_mouth_height": 1.18,
                "dual_pickup_standoff": grip[2] + 0.05,
            }[name]
            return [
                grip[0] + 0.04 * rot[0][0] - 0.075 * rot[0][1],
                grip[1] + 0.04 * rot[1][0] - 0.075 * rot[1][1],
                height,
            ]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "arx5_door_open_ready":
            door = state["entities"][self.config.door_ids[0]]
            return (
                self.cooperation["door_opened_by_door_arm"]
                and abs(door["angle_rad"]) >= self.config.door_access_angle_rad + 0.008
                and self._held_by(door, self.config.door_robot_id)
            )
        if name == "dual_retrieve_ready":
            door = state["entities"][self.config.door_ids[0]]
            if getattr(self, "_arx5_layout", False):
                return (
                    self.cooperation["door_opened_by_door_arm"]
                    and abs(door["angle_rad"]) >= 1.750
                    and abs(door["angular_velocity_rad_s"]) < 0.05
                    and self._held_by(door, self.config.door_robot_id)
                )
            return (
                self.cooperation["door_opened_by_door_arm"]
                and abs(door["angle_rad"]) >= self.config.door_access_angle_rad
                and abs(door["angular_velocity_rad_s"]) < 0.04
                and self._held_by(door, self.config.door_robot_id)
            )
        if name == "dual_pickup_aisle_ready":
            robot = state["robots"][self.config.retrieve_robot_id]
            target = self.expert_target(condition["target_query"], state, context, condition)
            return (
                dist(robot["finger_mid_position"], target) < 0.016
                and rotation_distance(robot["hand_quaternion"], condition["orientation_wxyz"])
                < 0.09
            )
        if name == "dual_parallel_ready":
            bottle = state["entities"][self.config.target_id]
            door = state["entities"][self.config.door_ids[0]]
            delivery = state["entities"]["delivery"]
            if getattr(self, "_arx5_layout", False):
                retrieve_arm = state["robots"][self.config.retrieve_robot_id]
                return (
                    self.cooperation["bottle_retrieved_by_retrieve_arm"]
                    and not self._held_by(bottle, self.config.retrieve_robot_id)
                    and not self.in_cabinet(state, self.config.target_id)
                    and dist(bottle["position"][:2], delivery["position"][:2]) < 0.14
                    and retrieve_arm["hand_position"][2] >= 0.98
                )
            # Clear the reverse wrist path before starting the close. Scale
            # the gate to the sampled mat so it still triggers in transport.
            mat_distance = dist(door["position"][:2], delivery["position"][:2])
            clearance = max(0.50, min(0.62, mat_distance - 0.018))
            return (
                self.cooperation["bottle_retrieved_by_retrieve_arm"]
                and self._held_by(bottle, self.config.retrieve_robot_id)
                and not self.in_cabinet(state, self.config.target_id)
                and dist(door["position"][:2], bottle["position"][:2]) > clearance
            )
        if name == "dual_closed_hold_ready":
            return self.cooperation["door_closed_by_door_arm"] and self.doors_closed(state)
        return super().expert_condition(name, state, context, condition)

    def doors_closed(self, state):
        doors = [state["entities"][n] for n in self.config.get("door_ids", ["cold_door"])]
        closed_lim = max(float(self.config.door_closed_angle_rad), 0.12)
        return all(
            abs(door["angle_rad"]) < closed_lim
            if "angle_rad" in door
            else abs(door["displacement_m"]) < 0.025
            for door in doors
        )

    def delivered(self, state):
        obj, pad = state["entities"][self.config.target_id], state["entities"]["delivery"]
        bottle_rotation = obj.get("rotation")
        min_up_dot = cos(radians(20.0))
        offset = [obj["position"][i] - pad["position"][i] for i in range(3)]
        pad_rotation = pad.get("rotation")
        if pad_rotation is not None:
            offset = [sum(pad_rotation[j][i] * offset[j] for j in range(3)) for i in range(3)]
        pad_half = pad.get("half_size", (0.08, 0.08, 0.005))
        inside = all(abs(offset[i]) <= pad_half[i] + 0.025 for i in range(2)) or (
            dist(obj["position"][:2], pad["position"][:2]) < max(pad_half[:2]) + 0.025
        )
        force = obj.get("contact_force_n") or {}
        hand_touch = max(
            force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0)
        ) >= 0.12 or any(
            max((r or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n")) >= 0.12
            for r in contact_forces_by_arm(obj).values()
        )
        z_err = abs(obj["position"][2] - obj.get("extents", obj["half_size"])[2] - pad["floor_z"])
        has_support = obj.get("support_contact_n", {}).get("delivery", 0.0) > 0.02 or z_err < 0.015
        return (
            (bottle_rotation is None or bottle_rotation[2][2] >= min_up_dot)
            and inside
            and z_err < 0.022
            and has_support
            and not obj.get("grasped", False)
            and not grasping_arm_ids(obj)
            and not hand_touch
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.05
        )

    def check_subtasks(self, state):
        peak = max(self.peak_temperatures[n] for n in self.config.retained_ids)
        self.opened = getattr(self, "opened", False) or self.doors_open(state)
        self.retrieved = getattr(self, "retrieved", False) or not self.in_cabinet(
            state, self.config.target_id
        )
        delivered = self.delivered(state)
        closed = self.doors_closed(state)
        retained = self.retained_food_supported(state)
        failure = ""
        if peak > self.config.temperature_limit_c:
            failure = "remaining_food_overheated"
        elif any(state["entities"][n]["position"][2] < 0.6 for n in self.temperatures):
            failure = "food_lost"
        if not failure:
            ready = delivered and closed and retained
            now = state["sim_time_s"]
            self.since = (now if self.since is None else self.since) if ready else None
        else:
            self.since = None
        complete = (
            not failure
            and self.since is not None
            and state["sim_time_s"] - self.since >= self.config.required_dwell_s
        )
        self._score_metrics = {
            "open_time_s": self.open_time_s,
            "remaining_peak_c": peak,
            **{key: float(value) for key, value in self.cooperation.items()},
        }
        return {
            "r1": self.opened,
            "r2": self.retrieved,
            "r3": delivered,
            "r4": self.retrieved and closed,
            "r5": self.retrieved and retained and peak <= self.config.temperature_limit_c,
            "native": complete,
        }, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "food_retrieved_and_cabinet_closed"
        return TaskStatus.RUNNING, ""
