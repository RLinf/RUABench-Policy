"""A single YAML sequence runner; skills own operations, tasks expose read-only queries."""

from copy import deepcopy
from dataclasses import replace
from math import isfinite, pi

import numpy as np

from ruabench.core.state import for_shared_contact_condition
from ruabench.experts.base import Decision, ExpertStepUnavailable
from ruabench.experts.state_fields import field


def named_arm_steps(arm_id, steps):
    """Expand the arm name once, without changing the caller's recipe."""
    result = deepcopy(steps)
    for step in result:
        if "arms" in step:
            raise ValueError("an arm stage cannot contain another arm stage")
        if "repeat" in step:
            step["repeat"]["steps"] = named_arm_steps(arm_id, step["repeat"]["steps"])
        else:
            if step.get("robot_id", arm_id) != arm_id:
                raise ValueError("arm stage step targets a different robot_id")
            step["robot_id"] = arm_id
    return result


def validate_recipe(specification, entities=None):
    """Reject ambiguous recipes at the YAML boundary, before starting Isaac."""
    if (
        set(specification) - {"steps"}
        or not isinstance(specification.get("steps"), list)
        or not specification["steps"]
    ):
        raise ValueError("expert requires nonempty steps")
    common = {"skill", "robot_id", "timeout_s", "until"}
    fields = {
        "grasp": {
            "via",
            "object_id",
            "settings",
            "settings_by_object",
            "support_id",
            "before_lift",
            "contacts",
        },
        "place": {
            "object_id",
            "target_id",
            "settings",
            "settings_by_object",
            "placement_goal",
            "release_when",
            "contacts",
            "target_query",
        },
        "handle": {
            "target_id",
            "operation",
            "threshold_m",
            "settings",
            "keep_grasp",
            "continue_grasp",
        },
        "press": {"target_id", "settings"},
        "slow_press": {"target_id", "settings"},
        "turn_handle": {
            "target_id",
            "angle_rad",
            "settings",
            "target_query",
            "continue_grasp",
            "keep_grasp",
            "contacts",
        },
        "set_gripper": {"width_m", "object_id", "gripper_closing_effort_n"},
        "wait": {"condition", "position_m", "target_id", "height_m", "grip", "object_id"},
        "move": {
            "via",
            "require_motion_complete",
            "time_scale",
            "keep_orientation",
            "orientation_wxyz",
            "goal",
            "position_m",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "grip",
            "object_id",
            "reference",
            "upright",
            "yaw_rad",
            "contacts",
            "linear_axis",
            "via",
        },
        "move_object": {
            "via",
            "keep_orientation",
            "require_motion_complete",
            "hold_at_target_until_ready",
            "gripper_closing_effort_n",
            "object_id",
            "position_m",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "orientation_tolerance_rad",
            "orientation_path_tolerance_rad",
            "path_position_cost_scale",
            "trajectory_completion_dwell_s",
            "measured_pose_feedback",
            "object_pose_recovery",
            "settle_recovery",
            "time_scale",
            "yaw_rad",
            "orientation_wxyz",
            "contacts",
            "predict_target",
            "prediction_horizon_s",
            "linear_axis",
            "linear_speed_m_s",
            "via",
        },
        "seat": {
            "object_id",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "yaw_rad",
            "orientation_wxyz",
            "contacts",
            "predict_target",
            "prediction_horizon_s",
        },
        "shake": {"object_id", "center_m", "amplitude_m", "angular_speed_rad_s"},
        "pour": {
            "object_id",
            "target_id",
            "feature_points_m",
            "feature_query",
            "tilt_rad",
            "tilt_axis",
            "height_m",
        },
    }

    def inspect(steps, held_by_arm=None):
        held_by_arm = {} if held_by_arm is None else held_by_arm
        for step in steps:
            if "arms" in step:
                arms = step["arms"]
                if set(step) - {"arms", "timeout_s"} or not isinstance(arms, dict) or not arms:
                    raise ValueError("arm stage requires a nonempty arms mapping")
                timeout = step.get("timeout_s", 1)
                if not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
                    raise ValueError("arm stage timeout must be positive and finite")
                for name, body in arms.items():
                    if (
                        not isinstance(name, str)
                        or not name
                        or not isinstance(body, dict)
                        or set(body) != {"steps"}
                        or not isinstance(body["steps"], list)
                        or not body["steps"]
                    ):
                        raise ValueError("each named arm requires nonempty steps")
                    inspect(named_arm_steps(name, body["steps"]), held_by_arm)
                continue
            if "repeat" in step:
                if set(step) != {"repeat"}:
                    raise ValueError("repeat is a separate sequence group")
                repeat = step["repeat"]
                if (
                    set(repeat) - {"steps", "targets", "selector"}
                    or not repeat.get("steps")
                    or ("targets" in repeat) == ("selector" in repeat)
                ):
                    raise ValueError("repeat requires steps and exactly one target source")
                inspect(repeat["steps"], held_by_arm)
                continue
            arm_id = step.get("robot_id", "__default__")
            held = held_by_arm.get(arm_id)
            kind = step.get("skill")
            if kind not in SKILLS:
                raise ValueError(f"unknown skill: {kind}")
            if set(step) - common - fields[kind]:
                raise ValueError(
                    f"unknown {kind} skill fields: {sorted(set(step) - common - fields[kind])}"
                )
            if "require_motion_complete" in step and not isinstance(
                step["require_motion_complete"], (bool, np.bool_)
            ):
                raise ValueError("require_motion_complete must be boolean")
            if kind == "move" and "orientation_wxyz" in step:
                from ruabench.core.types import Pose

                Pose((0, 0, 0), tuple(step["orientation_wxyz"]))
            if "via" in step:
                from ruabench.core.types import Pose, finite_tuple

                via = step["via"]
                if (
                    not isinstance(via, list)
                    or not 1 <= len(via) <= 8
                    or any(step.get(k) for k in ("goal", "object_pose_recovery", "settle_recovery"))
                ):
                    raise ValueError("via needs a Cartesian movement and one to eight waypoints")
                if kind == "grasp" and not step.get("settings", {}).get("continuous_pickup"):
                    raise ValueError("grasp via requires continuous_pickup")
                for waypoint in via:
                    if (
                        not isinstance(waypoint, dict)
                        or set(waypoint)
                        - {"position_m", "target_query", "orientation_wxyz", "height_m"}
                        or ("position_m" in waypoint) == ("target_query" in waypoint)
                    ):
                        raise ValueError("via point requires one position or target query")
                    if "position_m" in waypoint:
                        finite_tuple(waypoint["position_m"], 3)
                    if "orientation_wxyz" in waypoint:
                        Pose((0, 0, 0), waypoint["orientation_wxyz"])
            if step.get("timeout_s", 1) <= 0:
                raise ValueError("skill timeout must be positive")
            effort = step.get("gripper_closing_effort_n")
            if effort is not None and (
                isinstance(effort, (bool, np.bool_))
                or not isinstance(effort, (int, float, np.integer, np.floating))
                or not 0 <= effort <= 20
            ):
                raise ValueError("gripper_closing_effort_n must be finite and in [0, 20]")
            if (
                "orientation_tolerance_rad" in step
                and not 0 < step["orientation_tolerance_rad"] <= pi
            ):
                raise ValueError("orientation_tolerance_rad must be in (0, pi]")
            scale = step.get("time_scale", 1)
            if (
                isinstance(scale, (bool, np.bool_))
                or not isinstance(scale, (int, float, np.integer, np.floating))
                or not 1 <= scale <= 5
            ):
                raise ValueError("time_scale must be finite and within [1, 5]")
            guard = step.get("orientation_path_tolerance_rad")
            if guard is not None and (
                isinstance(guard, (bool, np.bool_))
                or not isinstance(guard, (int, float, np.integer, np.floating))
                or not 0 < guard < pi / 2
            ):
                raise ValueError("orientation_path_tolerance_rad must be finite and in (0, pi/2)")
            speed = step.get("linear_speed_m_s")
            if speed is not None and (
                isinstance(speed, (bool, np.bool_))
                or not isinstance(speed, (int, float, np.integer, np.floating))
                or not isfinite(speed)
                or speed <= 0
                or step.get("linear_axis") is None
            ):
                raise ValueError("linear_speed_m_s requires a positive finite speed and axis")
            position_cost = step.get("path_position_cost_scale", 0)
            if (
                isinstance(position_cost, (bool, np.bool_))
                or not isinstance(position_cost, (int, float, np.integer, np.floating))
                or not 0 <= position_cost < float("inf")
            ):
                raise ValueError("path_position_cost_scale must be finite and nonnegative")
            completion_dwell = step.get("trajectory_completion_dwell_s", 0)
            if (
                isinstance(completion_dwell, (bool, np.bool_))
                or not isinstance(completion_dwell, (int, float, np.integer, np.floating))
                or not 0 <= completion_dwell < float("inf")
                or (completion_dwell > 0 and not step.get("object_pose_recovery", False))
            ):
                raise ValueError(
                    "trajectory_completion_dwell_s requires object_pose_recovery and a finite nonnegative dwell"
                )
            if step.get("linear_axis") not in {None, "x", "y", "z"}:
                raise ValueError("linear_axis must be x, y or z")
            if kind == "move":
                from ruabench.experts.movement import validate_move_time_scale

                validate_move_time_scale(step)
            if kind == "grasp":
                if held is not None:
                    raise ValueError("cannot grasp while already holding an object")
                held = step["object_id"]
            elif kind == "set_gripper" and step.get("object_id") is not None:
                if held is not None and held != step["object_id"]:
                    raise ValueError("cannot clamp a different object while holding one")
                held = step["object_id"]
            elif (
                kind == "set_gripper"
                and not isinstance((guard_value := step.get("width_m")), (bool, np.bool_))
                and isinstance(guard_value, (int, float, np.integer, np.floating))
                and step["width_m"] >= 0.06
            ):
                held = None
            elif kind == "place":
                if held != step["object_id"]:
                    raise ValueError("place requires the previously grasped object")
                held = None
                step["target_id"]
            elif kind == "turn_handle":
                if step.get("continue_grasp") and held != step["target_id"]:
                    raise ValueError("continued turn requires the previously grasped object")
                if step.get("keep_grasp"):
                    if held not in (None, step["target_id"]):
                        raise ValueError("cannot turn while holding a different object")
                    held = step["target_id"]
                elif step.get("continue_grasp"):
                    held = None
            held_by_arm[arm_id] = held
            if entities is not None:
                for key in ("object_id", "target_id", "support_id", "robot_id", "ball_id"):
                    value = step.get(key)
                    if (
                        isinstance(value, str)
                        and not value.startswith("$")
                        and value not in entities
                    ):
                        raise ValueError(f"unknown entity: {value}")
            if kind in {"grasp", "place"}:
                from ruabench.experts.manipulation import PickPlaceSettings

                PickPlaceSettings(**step.get("settings", {}))
                if entities is not None and any(
                    name not in entities or entities[name].role != "movable"
                    for name in step.get("settings_by_object", {})
                ):
                    raise ValueError("settings_by_object must reference goal items")
                for values in step.get("settings_by_object", {}).values():
                    PickPlaceSettings(**{**step.get("settings", {}), **values})
            elif kind == "move_object" and (
                "settle_recovery" in step or "object_pose_recovery" in step
            ):
                from ruabench.experts.movement import Movement

                Movement(step, None)
            elif kind in {"handle", "turn_handle"}:
                from ruabench.experts.mechanisms import HandleSettings

                HandleSettings(**step.get("settings", {}))
                if kind == "turn_handle":
                    from ruabench.experts.mechanisms import HingeSkill

                    HingeSkill(
                        step["target_id"],
                        step["angle_rad"],
                        step.get("settings"),
                        keep_grasp=step.get("keep_grasp", False),
                        until=(lambda state: False) if "until" in step else None,
                    )
            elif kind == "press":
                from ruabench.experts.mechanisms import PressSettings

                PressSettings(**step.get("settings", {}))
                step["until"]
            elif kind == "slow_press":
                from ruabench.experts.slow_press import SlowPressSettings

                settings = step["settings"]
                if not isinstance(settings, str) or not settings.startswith("$"):
                    SlowPressSettings(**settings)
                step["until"]
            elif kind == "set_gripper":
                from ruabench.core.types import GripperGoal

                width = step["width_m"]
                if not isinstance(width, str) or not width.startswith("$"):
                    GripperGoal(step.get("robot_id", "gripper"), width)

    inspect(specification["steps"])
    return deepcopy(specification)


def bind(data, item):
    if isinstance(data, str) and data.startswith("$"):
        value = item
        for key in data[1:].split("."):
            value = value[key]
        return deepcopy(value)
    if isinstance(data, dict):
        # Repeat steps are bound later, against that repeat's selector item.
        if "repeat" in data:
            return data
        # Each lane starts with its parent's item and may select its own
        # targets in a nested repeat. Preserve all lane templates until then.
        if "arms" in data and isinstance(data.get("arms"), dict):
            return {
                key: value if key == "arms" else bind(value, item) for key, value in data.items()
            }
        return {key: bind(value, item) for key, value in data.items()}
    if isinstance(data, list):
        return [bind(value, item) for value in data]
    return data


class SkillSequence:
    """One active skill; repeat frames contain data, never robot or planner resources."""

    def __init__(self, specification, task=None, *, _validated=False):
        self.steps = (
            specification["steps"] if _validated else validate_recipe(specification)["steps"]
        )
        self.task = task
        self.phase = "pending"
        self.failure = None

    def arm_stage_lanes(self, specification):
        return {
            name: SkillSequence(
                {"steps": named_arm_steps(name, body["steps"])},
                task=self.task,
                _validated=True,
            )
            for name, body in specification["arms"].items()
        }

    def reset(self, state, *, item=None):
        self.frames = [
            {"steps": self.steps, "index": 0, "item": deepcopy(item) if item else {}, "done": set()}
        ]
        self.context = {}
        self.active = None
        self.active_arm_id = None
        self.arm_contexts = {}
        self.failure = None
        self.phase = "pending"
        self.condition_times = {}
        self.next_selection_s = state["sim_time_s"]

    def condition(self, condition, state):
        if condition is None:
            return False
        if "all" in condition:
            return all(self.condition(c, state) for c in condition["all"])
        if "any" in condition:
            return any(self.condition(c, state) for c in condition["any"])
        if "counter_field" in condition:
            ready = field(state, condition["counter_field"]) > self.active.counter_before
        elif "name" in condition:
            if self.task is None:
                raise ValueError("named condition requires task")
            if getattr(self.task, "expert_conditions_use_shared_contacts", False):
                state = for_shared_contact_condition(state)
            ready = self.task.expert_condition(condition["name"], state, self.context, condition)
        elif "elapsed_s" in condition:
            ready = state["sim_time_s"] - self.active.started_s >= condition["elapsed_s"]
        else:
            value = field(state, condition["field"])
            ready = (
                ("min" not in condition or value >= condition["min"])
                and ("max" not in condition or value <= condition["max"])
                and ("equals" not in condition or value == condition["equals"])
            )
        dwell = condition.get("dwell_s", 0)
        if not dwell:
            return bool(ready)
        key = id(condition)
        if not ready:
            self.condition_times.pop(key, None)
            return False
        self.condition_times.setdefault(key, state["sim_time_s"])
        return state["sim_time_s"] - self.condition_times[key] >= dwell

    def recover_motion_failure(self, state, feedback):
        from ruabench.core.state import for_arm

        if getattr(self.active, "multi_arm", False):
            recover = getattr(self.active, "recover_motion_failure", None)
            if recover is not None:
                return recover(state, feedback)
        if isinstance(feedback, dict):
            feedback = feedback.get(self.active_arm_id)
        recover = getattr(self.active, "recover_motion_failure", None)
        arm_state = for_arm(state, self.active_arm_id)
        decision = recover(arm_state, feedback) if recover is not None else None
        return decision if decision is not None else self._retry_active_skill(arm_state)

    def _retry_active_skill(self, state):
        retry = getattr(self.task, "expert_retry_index", None)
        if retry is None or not self.frames or self.active_arm_id is None:
            return None
        frame = self.frames[-1]
        index = retry(state, frame["steps"], frame["index"], getattr(self.active, "phase", None))
        if index is None:
            return None
        frame["index"] = index
        self.active = None
        self.condition_times.clear()
        return Decision("cancel", reason="retry_lost_placement", gripper_closing_effort_n=0.0)

    @staticmethod
    def _failed_decision(state, decision):
        # Only an explicitly enabled additive effort needs clearing. Ordinary
        # phase-completion cancellations must keep supporting the held object.
        if (
            state.get("robot", {}).get("gripper_closing_effort_n", 0) > 0
            or (decision.gripper_closing_effort_n or 0) > 0
        ):
            return replace(decision, gripper_closing_effort_n=0.0)
        return decision

    def step(self, state, feedback):
        from ruabench.core.state import for_arm

        if self.active is not None:
            state = for_arm(state, self.active_arm_id)
        if isinstance(feedback, dict) and not getattr(self.active, "multi_arm", False):
            feedback = feedback[self.active_arm_id or state["robot"]["robot_id"]]
        self.current_state = state
        if self.task is not None:
            self.task.expert_observe(state, self.context)
        if self.failure:
            return self._failed_decision(
                state, Decision("finish", reason=self.failure, status="failed")
            )
        if self.active is not None:
            if (
                self.timeout is not None
                and state["sim_time_s"] - self.active.started_s > self.timeout
            ):
                retry = self._retry_active_skill(state)
                if retry is not None:
                    return retry
                self.failure = f"{self.phase}: skill timeout"
                diagnose = getattr(self.active, "failure_diagnostics", None)
                return self._failed_decision(
                    state,
                    Decision(
                        "cancel",
                        reason=self.failure,
                        status="failed",
                        diagnostics=diagnose(state, feedback, "skill_timeout")
                        if diagnose
                        else None,
                    ),
                )
            decision = self.active.step(state, feedback)
            if decision.status == "failed":
                retry = self._retry_active_skill(state)
                if retry is not None:
                    return retry
                self.failure = f"{self.phase}: {decision.reason}"
                return self._failed_decision(state, decision)
            if decision.status != "succeeded":
                return decision
            if getattr(self.active, "keep_grasp", False):
                self.context["held_handle"] = self.active
            self.active = None
            self.condition_times.clear()
            self.frames[-1]["index"] += 1
            # Preserve explicit effort writes even when an already-open gripper
            # completes immediately and its successful decision is consumed here.
            return Decision(
                gripper_closing_effort_n=decision.gripper_closing_effort_n, arms=decision.arms
            )
        while self.frames:
            frame = self.frames[-1]
            if frame["index"] == len(frame["steps"]):
                self.frames.pop()
                if self.frames:
                    parent = self.frames[-1]
                    parent["done"].add(frame["key"])
                continue
            entry = frame["steps"][frame["index"]]
            if "repeat" in entry:
                repeat = entry["repeat"]
                if "targets" in repeat:
                    targets = repeat["targets"]
                    finished = True
                else:
                    if self.task is None:
                        raise ValueError("selector requires task")
                    if state["sim_time_s"] < self.next_selection_s:
                        return Decision()
                    self.next_selection_s = state["sim_time_s"] + 0.05
                    targets, finished = self.task.expert_targets(
                        bind(repeat["selector"], frame["item"]), state, frame["done"], self.context
                    )
                candidates = [item for item in targets if item["key"] not in frame["done"]]
                if not candidates:
                    if finished:
                        frame["index"] += 1
                        frame["done"].clear()
                        continue
                    return Decision()
                item = candidates[0]
                self.frames.append(
                    {
                        "steps": repeat["steps"],
                        "index": 0,
                        "item": item,
                        "key": item["key"],
                        "done": set(),
                    }
                )
                continue
            step = bind(entry, frame["item"])
            if "arms" in step:
                from ruabench.experts.arm_stage import ArmStage

                self.active_arm_id = None
                self.active = ArmStage(step, self)
                self.active.reset(state, item=frame["item"])
                self.timeout = step.get("timeout_s")
                self.phase = f"{len(self.frames) - 1}:{frame['index']}:arms"
                return Decision(arms={})
            arms = state.get("robots", {})
            arm_id = step.get("robot_id")
            if len(arms) > 1 and arm_id is None:
                raise ValueError("multi-arm expert steps require robot_id")
            self.active_arm_id = arm_id or state.get("robot", {}).get("robot_id")
            state = for_arm(state, self.active_arm_id)
            self.context = self.arm_contexts.setdefault(
                self.active_arm_id, self.context if not self.arm_contexts else {}
            )
            if self.task is not None:
                try:
                    step = self.task.expert_step(step, state)
                except ExpertStepUnavailable as error:
                    self.phase = f"{len(self.frames) - 1}:{frame['index']}:{step['skill']}"
                    self.failure = f"{self.phase}: {error}"
                    return self._failed_decision(
                        state, Decision("finish", reason=self.failure, status="failed")
                    )
            self.phase = f"{len(self.frames) - 1}:{frame['index']}:{step['skill']}"
            task_skills = getattr(self.task, "expert_skills", {})
            factory = task_skills.get(step["skill"]) or SKILLS[step["skill"]]
            self.active = factory(step, self)
            self.active.reset(state)
            self.timeout = step.get("timeout_s")
            return Decision()
        self.phase = "completed"
        return Decision("finish", status="succeeded")


def manipulation(step, sequence, *, skill_type=None):
    from ruabench.experts.manipulation import Manipulation

    goal = None
    if step.get("placement_goal"):
        from ruabench.task.shared.predicates import Goal as Goal

        goal = Goal(**step["placement_goal"])
    settings = {
        **step.get("settings", {}),
        **step.get("settings_by_object", {}).get(step["object_id"], {}),
    }
    profile = getattr(getattr(sequence, "task", None), "expert_manipulation_settings", None)
    if profile is not None:
        settings.update(profile(step))
    until = (lambda state: sequence.condition(step["until"], state)) if "until" in step else None
    skill = (skill_type or Manipulation)(
        step["object_id"],
        step.get("target_id"),
        settings,
        operation=step["skill"],
        goal=goal,
        until=until,
    )
    skill.release_when = (
        (lambda state: sequence.condition(step["release_when"], state))
        if "release_when" in step
        else None
    )
    skill.support_ids = (step["support_id"],) if "support_id" in step else ()
    skill.retry_grasp = getattr(getattr(sequence, "task", None), "retry_grasp_candidate", None)
    skill.retarget_grasp = getattr(getattr(sequence, "task", None), "retarget_conveyor_grasp", None)
    skill.contacts = tuple((name, tuple(links)) for name, links in step.get("contacts", []))
    if step.get("via"):

        def approach_route(state):
            points = []
            for waypoint in step["via"]:
                point = (
                    sequence.task.expert_target(
                        waypoint["target_query"],
                        state,
                        sequence.context,
                        waypoint,
                    )
                    if "target_query" in waypoint
                    else waypoint["position_m"]
                )
                points.append((point, waypoint.get("orientation_wxyz")))
            return points

        skill.approach_route = approach_route
    skill.before_lift = (
        (lambda state: sequence.condition(step["before_lift"], state))
        if "before_lift" in step
        else None
    )
    skill.destination = (
        (
            lambda state: sequence.task.expert_target(
                step["target_query"], state, sequence.context, {**step, "settings": settings}
            )
        )
        if "target_query" in step
        else None
    )
    return skill


def handle(step, sequence):
    from ruabench.experts.mechanisms import HandleSkill
    from ruabench.task.shared.predicates import Goal as Goal

    goal = Goal(
        "handle", step["operation"], target=step["target_id"], threshold_m=step.get("threshold_m")
    )
    if step.get("continue_grasp"):
        skill = sequence.context.pop("held_handle")
        skill.retarget(goal, sequence.current_state, keep_grasp=step.get("keep_grasp", False))
        skill.continuing = True
        return skill
    return HandleSkill(goal, step.get("settings"), keep_grasp=step.get("keep_grasp", False))


def press(step, sequence):
    from ruabench.experts.mechanisms import PressSkill

    condition = step["until"]
    return PressSkill(
        step["target_id"],
        step.get("settings"),
        until=lambda state: sequence.condition(condition, state),
        counter_field=condition.get("counter_field"),
    )


def slow_press(step, sequence):
    from ruabench.experts.slow_press import SlowPressSkill

    return SlowPressSkill(
        step["target_id"],
        step["settings"],
        until=lambda state: sequence.condition(step["until"], state),
    )


def turn_handle(step, sequence):
    from ruabench.experts.mechanisms import HingeSkill

    if step.get("continue_grasp") and isinstance(sequence.context.get("held_handle"), HingeSkill):
        sequence.context.pop("held_handle")
    query = (
        (
            lambda state: sequence.task.expert_target(
                step["target_query"], state, sequence.context, step
            )
        )
        if "target_query" in step
        else None
    )
    return HingeSkill(
        step["target_id"],
        step["angle_rad"],
        step.get("settings"),
        query=query,
        continue_grasp=step.get("continue_grasp", False),
        keep_grasp=step.get("keep_grasp", False),
        until=(lambda state: sequence.condition(step["until"], state)) if "until" in step else None,
        contacts=tuple((entity, tuple(links)) for entity, links in step.get("contacts", [])),
    )


def movement(step, sequence):
    from ruabench.experts.movement import Movement

    return Movement(step, sequence)


def liquid(step, sequence):
    from ruabench.experts.liquid import LiquidOperation

    return LiquidOperation(step, sequence)


# Register an actual operation here. Task IDs and workflow types do not belong here.
SKILLS = {
    "grasp": manipulation,
    "place": manipulation,
    "handle": handle,
    "turn_handle": turn_handle,
    "press": press,
    "slow_press": slow_press,
    "move": movement,
    "set_gripper": movement,
    "wait": movement,
    "move_object": movement,
    "seat": movement,
    "shake": liquid,
    "pour": liquid,
}
