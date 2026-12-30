"""Two-arm schedule for inspecting all tiles and filling the moving number trays."""

import json
import os
from dataclasses import replace
from itertools import chain
from math import dist
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ruabench.core.state import grasping_arm_ids
from ruabench.core.types import EEGoal
from ruabench.env.planner.kinematics.peer_planning import future
from ruabench.experts.base import Decision
from ruabench.experts.robot_state import robot_view
from ruabench.experts.sequence import SkillSequence, bind
from ruabench.experts.tile_delivery import delivery_route, peer_boxes
from ruabench.experts.tile_entry import approach_options, live_entry, screen_options
from ruabench.experts.tile_geometry import FlipGeometry, box_gaps, collider_boxes, rotation
from ruabench.experts.tile_loaded_exit import loaded_exit
from ruabench.experts.tile_relay import duration, select_relay, window
from ruabench.task.shared.rules import slot_state


class TileScheduler(SkillSequence):
    def reset(self, state):
        super().reset(state)
        self.parallel_branches = {}
        self.jobs = {}
        self.regrasp_settings = {}
        self.done = {"inspect_tiles": set(), "rules": set()}
        self.safety = None
        self.serial = os.environ.get("RUABENCH_TILE_SERIAL_REFERENCE") == "1"
        self.bases = {
            e.entity_id: tuple(e.position) for e in self.task.definitions if e.role == "robot"
        }
        self.owners = {
            e.entity_id: min(
                self.bases,
                key=lambda arm: dist(self.bases[arm], state["entities"][e.entity_id]["position"]),
            )
            for e in self.task.definitions
            if e.role == "movable"
        }
        self.ready_joints = {arm: list(state["robots"][arm]["joint_pos"][:7]) for arm in self.bases}
        self.assignments = {arm: 0 for arm in self.bases}
        self.audit_dir = os.environ.get("RUABENCH_TILE_AUDIT_DIR")
        self.last_sample = -1.0
        self.delivery_after = None
        self.delivered_by = {}
        self.entry_options = {}
        self.return_due = None
        self.relay = None
        self.done["relay"] = set()
        self.done["clear_lane"] = set()
        self.next_delivery_check = 0.0

    def prepare_geometry(self, slot):
        self.motions = slot.motion.executors
        from ruabench.env.planner.kinematics.peer_planning import configure_panda_content

        configure_panda_content(slot.motion.config["python"])
        scene = slot.motion.executors[slot.world.robot.robot_id].scene
        boxes = []
        for group, colliders in scene.collider_meshes.items():
            if scene.part_owners.get(group, group) == "carrier0":
                for vertices, _ in colliders:
                    cloud = np.array(vertices)
                    boxes.append([cloud.min(axis=0), cloud.max(axis=0)])
        if not boxes:
            raise ValueError("moving carrier collision geometry missing")
        bases = {}
        for arm, motion in slot.motion.executors.items():
            pose = motion.robot.description()["base_pose"]
            matrix = np.eye(4)
            matrix[:3, :3] = rotation(pose["orientation_wxyz"])
            matrix[:3, 3] = pose["position_m"]
            bases[arm] = matrix
        self.geometry = FlipGeometry(collider_boxes(slot.world, self.task), boxes, bases)
        rail_file, rail_pose = next(
            (file, pose) for key, file, pose in scene.parts if key == "fixture:conveyor"
        )
        self.geometry.set_flat_geometry(rail_file, rail_pose, scene.covers)

    def record(self, filename, **row):
        if self.audit_dir:
            with (Path(self.audit_dir) / filename).open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")

    def candidates(self, state, group):
        if group == "rules" and any(v is None for v in state["rule"]["labels"]):
            return []
        busy = {job["object_id"] for job in self.jobs.values()}
        targets, _ = self.task.expert_targets(group, state, self.done[group], {})
        return [
            t
            for t in targets
            if t["key"] not in self.done[group]
            and t["object_id"] not in busy
            and not grasping_arm_ids(state["entities"][t["object_id"]])
        ]

    def entry_envelope(self, state, arm, job):
        """Horizontal sweep of the wrist and open hand around the tile during vertical entry."""
        model = self.geometry.model
        q = job["landing"]["turns"][0]["approach_q"]
        robot = state["robots"][arm]
        links = model.transforms(q, self.geometry.bases[arm], robot["gripper_max_width_m"])
        # Use the same open-finger padding that the synchronized guard applies.
        spheres = model.cover(links)
        mask = np.isin(
            model.labels, ("panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger")
        )
        spheres[np.char.find(model.labels.astype(str), "finger") >= 0, 3] += 0.020
        center = np.array(state["entities"][job["object_id"]]["position"][:2])
        radius = max(np.linalg.norm(spheres[mask, :2] - center, axis=1) + spheres[mask, 3])
        measured = robot["joint_pos"][:7]
        # A conservative scheduling hint. The native guard still checks actual timed paths.
        approach = []
        for sample in np.linspace(measured, q, 12):
            sweep = model.cover(
                model.transforms(sample, self.geometry.bases[arm], robot["finger_gap"])
            )
            sweep[np.char.find(model.labels.astype(str), "finger") >= 0, 3] += 0.020
            approach.append(sweep)
        return center, radius, np.vstack(approach)

    def order_entries(self, state, arm, job):
        if not self.assignments[arm] or job["group"] != "inspect_tiles":
            return
        for peer, previous in self.jobs.items():
            if previous["group"] != "inspect_tiles" or self.assignments[peer] < 2:
                continue
            center, radius, sweep = self.entry_envelope(state, arm, job)
            other, other_radius, peer_sweep = self.entry_envelope(state, peer, previous)
            gap = float(np.linalg.norm(center - other) - radius - other_radius)
            approach_gap = float(
                (
                    cdist(sweep[:, :3], peer_sweep[:, :3]) - sweep[:, 3, None] - peer_sweep[:, 3]
                ).min()
            )
            if min(gap, approach_gap) >= 0.040:
                continue
            # Both jobs use overlapping work areas. Finish the admitted inspection,
            # then vacate it empty-handed before submitting the second approach.
            job["entry_after"] = previous["key"]
            job["entry_peer"] = peer
            child = self.parallel_branches[peer]
            clear_goal = dict(child.steps[0]["goal"], positions_rad=self.ready_joints[peer])
            child.steps.append(dict(skill="move", robot_id=peer, goal=clear_goal))
            self.record(
                "entry-order.jsonl",
                event="ordered",
                t=state["sim_time_s"],
                arm=arm,
                peer=peer,
                object_id=job["object_id"],
                prior=previous["key"],
                envelope_gap_m=gap,
                sampled_approach_gap_m=approach_gap,
                peer_measured_q=state["robots"][peer]["joint_pos"][:7],
                measured_q=state["robots"][arm]["joint_pos"][:7],
            )

    def install_entry(self, arm, job, choice):
        child = self.parallel_branches[arm]
        posture = choice["posture"]
        child.steps[0]["goal"]["positions_rad"] = posture["approach_q"]
        job["landing"]["turns"][0] = posture
        grasp = child.steps[1]["settings"]
        offset = abs(grasp["grasp_tool_offset_m"][0])
        yaw = choice["yaw"]
        grasp.update(
            approach_clearance_m=float(choice["height"]),
            grasp_orientation_wxyz=[0, 0, 1, 0] if yaw else [0, 1, 0, 0],
            grasp_tool_offset_m=[-offset if yaw else offset, 0, 0],
        )
        if "via" in choice:
            goal = dict(child.steps[0]["goal"], positions_rad=choice["via"])
            child.steps.insert(0, dict(skill="move", robot_id=arm, goal=goal))

    def handoff_ready(self, state, arm, job):
        peer = job["handoff_peer"]
        peer_job = self.jobs.get(peer)
        robot = state["robots"][peer]
        q = np.asarray(robot["joint_pos"][:7])
        ready = self.ready_joints[peer]
        empty = not any(peer in grasping_arm_ids(b) for b in state["entities"].values())
        if job.get("return_requested") and peer_job is not None:
            return False
        if job.get("return_requested") and (not empty or max(abs(q - ready)) > 0.05):
            self.failure = f"{peer}: second-batch return did not reach the empty ready pose"
            return False
        if peer_job is not None:
            branch = self.parallel_branches[peer]
            active = branch.active
            if not empty or getattr(active, "phase", None) != "retreat":
                return False
            if "screened_peer_q" in job and max(abs(q - job["screened_peer_q"])) < 0.10:
                return False
        now = state["sim_time_s"]
        path = future(self.motions[peer], robot, now)
        loads = [
            self.safety.cargo(self.motions[r], state["robots"][r], state["entities"])
            for r in self.safety.arm_ids
        ]
        options = approach_options(self, state, arm, job)
        if job.get("return_requested") and "screened_pickup" in job:
            options = chain((job["screened_pickup"],), options)
        choice = screen_options(self, state, arm, job, path, loads, options, check_grip=True)
        self.record(
            "handoff.jsonl",
            event="screen_entry",
            t=now,
            arm=arm,
            peer=peer,
            object_id=job["object_id"],
            peer_q=q.tolist(),
            empty=empty,
            peer_ready_error_rad=float(max(abs(q - ready))),
            choice=choice,
        )
        if choice is not None:
            self.install_entry(arm, job, choice)
            job.pop("screened_pickup", None)
            job["lift_peer"] = peer
            del job["handoff_peer"]
            return True
        job["screened_peer_q"] = q.tolist()
        if peer_job is not None:
            job["handoff_released"] = peer_job["object_id"]
            return False
        if not empty or max(abs(q - ready)) <= 0.05:
            self.failure = f"{arm}: no screened approach to grasp at batch transition"
            return False
        margin = self.empty_path(state, peer, [ready], "table_support")
        self.record(
            "handoff.jsonl",
            event="screen_return",
            t=now,
            arm=peer,
            measured_q=q.tolist(),
            ready_q=ready,
            extra_margin_m=margin,
        )
        if margin is None:
            self.failure = f"{peer}: no screened empty return at batch transition"
            return False
        released = job.get("handoff_released") or next(
            (name for name in self.done["inspect_tiles"] if self.owners.get(name) == peer), None
        )
        if released is None:
            self.failure = f"{peer}: missing completed inspection at batch transition"
            return False
        job["return_requested"] = True
        self.start_ready_return(state, peer, "second-batch entry", margin, released=released)
        return False

    def entry_ready(self, state, arm, job):
        if "handoff_peer" in job and not self.handoff_ready(state, arm, job):
            return False
        prior = job.get("entry_after")
        if prior is None:
            return True
        peer = job["entry_peer"]
        if prior not in self.done["inspect_tiles"]:
            leading = self.jobs[peer]
            body = state["entities"][leading["object_id"]]
            shift = leading.get("lateral_target")
            if shift is None or grasping_arm_ids(body) != (peer,):
                return False
            start, target = map(np.asarray, shift)
            sign = np.sign(target[1] - start[1])
            progress = float(sign * (body["position"][1] - start[1]))
            if progress < max(0.040, abs(target[1] - start[1]) * 0.75):
                return False
            if state["sim_time_s"] < job.get("next_entry_check", 0):
                return False
            job["next_entry_check"] = state["sim_time_s"] + 0.10
            choice = live_entry(self, state, arm, job, peer)
            if choice is None:
                return False
            self.install_entry(arm, job, choice)
            job["lift_peer"] = peer
            self.entry_options.pop(arm, None)
            self.record(
                "entry-order.jsonl",
                event="admitted_while_flipping",
                t=state["sim_time_s"],
                arm=arm,
                peer=peer,
                object_id=job["object_id"],
                lateral_travel_m=progress,
                **choice,
            )
            del job["entry_after"]
            return True
        measured = np.asarray(state["robots"][peer]["joint_pos"][:7])
        deviation = float(np.max(np.abs(measured - self.ready_joints[peer])))
        if (
            any(peer in grasping_arm_ids(body) for body in state["entities"].values())
            or deviation > 0.05
        ):
            self.failure = f"{peer}: shared entry area not cleared after the empty-hand return"
            return False
        self.record(
            "entry-order.jsonl",
            event="admitted",
            t=state["sim_time_s"],
            arm=arm,
            object_id=job["object_id"],
            peer=peer,
            measured_ready_error_rad=deviation,
        )
        del job["entry_after"]
        return True

    def assign(self, state, arm, group, item):
        name = item["object_id"]
        job = dict(
            robot_id=arm,
            group=group,
            key=item["key"],
            object_id=name,
            slot=item.get("j"),
            assigned_s=state["sim_time_s"],
        )
        item = dict(item)
        if group == "inspect_tiles":
            reserved = {
                v["object_id"]: v["landing"]["xy"] for v in self.jobs.values() if "landing" in v
            }
            skills = [
                {**s["settings"], **s.get("settings_by_object", {}).get(name, {})}
                for s in self.steps[0]["repeat"]["steps"]
                if s["skill"] in {"grasp", "place"}
            ]
            prior = next(
                (key for key in self.done["inspect_tiles"] if self.owners[key] == arm), None
            )
            outer = prior if arm == "panda" and self.assignments[arm] == 1 else None
            landing = self.geometry.choose(
                state,
                arm,
                name,
                reserved,
                skills,
                lateral=self.assignments[arm] > 0,
                outer_tile=outer,
            )
            if landing is None:
                self.failure = f"{arm}/{name}: no screened approach connects both quarter turns"
                self.record("jobs.jsonl", event="failed", reason=self.failure, **job)
                return
            landing["original_xy"] = landing["xy"].copy()
            self.regrasp_settings[arm] = skills[2:]
            job["landing"] = landing
            source = state["entities"][name]["position"][:2]
            if self.assignments[arm] and abs(landing["xy"][1] - source[1]) >= 0.040:
                job["lateral_target"] = [source, landing["xy"].copy()]
            neutral = item["neutral_joint_goal"]
            item["neutral_joint_goal"] = {
                **neutral,
                "positions_rad": landing["turns"][0]["approach_q"],
            }
        steps = []
        grip_index = 0
        for template in self.steps[int(group == "rules")]["repeat"]["steps"]:
            step = {**bind(template, item), "robot_id": arm}
            if group == "inspect_tiles" and step["skill"] == "grasp":
                if grip_index:
                    goal = {
                        **item["neutral_joint_goal"],
                        "positions_rad": landing["turns"][grip_index]["approach_q"],
                    }
                    steps.append({"skill": "move", "robot_id": arm, "goal": goal})
                grip_index += 1
                settings = dict(step["settings"])
                step.pop("settings_by_object", None)
                yaw = job["landing"]["yaw"]
                offset = abs(settings["grasp_tool_offset_m"][0])
                settings.update(
                    grasp_orientation_wxyz=[0, 0, 1, 0] if yaw else [0, 1, 0, 0],
                    grasp_tool_offset_m=[-offset if yaw else offset, 0, 0],
                )
                step["settings"] = settings
            steps.append(step)
            if (
                group == "inspect_tiles"
                and step["skill"] == "grasp"
                and grip_index == 1
                and "lateral_target" in job
            ):
                body = state["entities"][name]
                steps.append(
                    dict(
                        skill="move_object",
                        robot_id=arm,
                        object_id=name,
                        position_m=list(body["position"]),
                        orientation_wxyz=list(body["orientation_wxyz"]),
                        orientation_path_tolerance_rad=0.12,
                        timeout_s=15.0,
                    )
                )
        child = SkillSequence({"steps": steps}, task=self.task)
        child.reset(robot_view(state, arm))
        if "landing" in job:
            child.context["tile_landing_xy"] = job["landing"]["xy"]
        if group == "inspect_tiles" and self.assignments[arm] and not self.serial:
            peer = next(r for r in self.bases if r != arm)
            if self.assignments[peer] == 1:
                job["handoff_peer"] = peer
        self.order_entries(state, arm, job)
        self.parallel_branches[arm] = child
        self.jobs[arm] = job
        self.assignments[arm] += 1
        self.record("jobs.jsonl", event="assigned", **job)

    def prepare_regrasp(self, state, arm, child, job):
        if job["group"] != "inspect_tiles" or not child.frames:
            return
        index = child.frames[-1]["index"]
        active = child.active
        name = job["object_id"]
        if (
            active is None
            and index < len(child.steps)
            and child.steps[index]["skill"] == "move_object"
        ):
            # Translate at measured lift height and attitude before the first quarter turn.
            body = state["entities"][name]
            child.steps[index].update(
                position_m=[*job["landing"]["xy"], body["position"][2]],
                orientation_wxyz=list(body["orientation_wxyz"]),
            )
        if active is not None:
            if (
                getattr(active, "operation", None) == "place"
                and active.phase == "release"
                and "edge_low_q" not in job
                and self.task.expert_condition("tile_edge_parked", state, {}, {"object_id": name})
            ):
                job["edge_low_q"] = list(state["robots"][arm]["joint_pos"][:7])
            return
        if (
            not 0 < index < len(child.steps) - 1
            or child.steps[index - 1]["skill"] != "place"
            or child.steps[index]["skill"] != "move"
            or child.steps[index + 1]["skill"] != "grasp"
        ):
            return
        landing = job["landing"]
        event = dict(t=state["sim_time_s"], arm=arm, object_id=name, prior_xy=landing["xy"])
        if job.get("first_turn_forecast_clear"):
            self.record("regrasps.jsonl", **event, choice="retain_screened_approach")
            return
        reservations = {
            other["object_id"]: other["landing"]["xy"]
            for rid, other in self.jobs.items()
            if rid != arm and "landing" in other
        }
        body = state["entities"][name]
        if grasping_arm_ids(body) or not self.task.expert_condition(
            "tile_edge_parked", state, {}, {"object_id": name}
        ):
            self.failure = f"{arm}/{name}: side-standing tile lost support before regrasp"
        else:
            choice = self.geometry.select_regrasp(
                state,
                arm,
                name,
                reservations,
                landing,
                self.regrasp_settings[arm],
                job.get("edge_low_q"),
            )
            if choice is not None:
                child.steps[index]["goal"]["positions_rad"] = choice["approach_q"]
                grasp = child.steps[index + 1]["settings"]
                yaw = choice["yaw"]
                offset = abs(grasp["grasp_tool_offset_m"][0])
                grasp.update(
                    grasp_orientation_wxyz=[0, 0, 1, 0] if yaw else [0, 1, 0, 0],
                    grasp_tool_offset_m=[-offset if yaw else offset, 0, 0],
                )
                landing["turns"][1] = choice
                landing["xy"] = child.context["tile_landing_xy"] = choice["xy"]
                self.record("regrasps.jsonl", **event, choice="reverse_placement", posture=choice)
                return
            self.failure = (
                f"{arm}/{name}: no connected second-grasp branch in the screened candidates"
            )
        self.record("regrasps.jsonl", **event, choice="failed", reason=self.failure)
        self.record(
            "jobs.jsonl", event="failed", time_s=state["sim_time_s"], reason=self.failure, **job
        )

    def review_turn(self, state, arm, child, job, decision):
        active = child.active
        if (
            job["group"] != "inspect_tiles"
            or decision.held != job["object_id"]
            or not isinstance(decision.goal, EEGoal)
            or active is None
            or getattr(active, "operation", None) != "place"
            or active.phase not in ("transfer", "prelower")
            or decision.goal.orientation_path_tolerance_rad is None
        ):
            return decision
        index = child.frames[-1]["index"]
        first = any(step["skill"] == "grasp" for step in child.steps[index + 1 :])
        prelower = active.phase == "prelower"
        if prelower and (not first or decision.goal.linear_axis != "z"):
            return decision
        goal = decision.goal
        if prelower:
            robot = state["robots"][arm]
            goal = replace(
                goal,
                pose=replace(
                    goal.pose,
                    position_m=robot["hand_position"],
                    orientation_wxyz=robot["hand_quaternion"],
                ),
            )
        reservations = {
            j["object_id"]: j["landing"]["xy"]
            for r, j in self.jobs.items()
            if r != arm and "landing" in j
        }
        landing = job["landing"]
        choice = self.geometry.review_held_turn(
            state,
            arm,
            job["object_id"],
            reservations,
            landing,
            goal,
            active.settings,
            self.regrasp_settings[arm] if first else None,
        )
        if choice["choice"] == "no_clear_column" and not first and active.phase == "transfer":
            alternate = self.geometry.alternate_flat_yaw(
                state, arm, job["object_id"], reservations, landing, goal, active.settings
            )
            if alternate:
                goal, active.settings, choice = alternate
                decision = replace(decision, goal=goal)
        if first:
            job["first_turn_forecast_clear"] = bool(
                choice.get("after")
                and choice["after"]["joint_margin_rad"] >= 0.08
                and choice["after"]["self_gap_m"] >= 0.018
            )
        self.record(
            "held-turns.jsonl",
            t=state["sim_time_s"],
            arm=arm,
            object_id=job["object_id"],
            first_quarter=first,
            prelower=prelower,
            previous_xy=landing["xy"],
            **choice,
        )
        if choice["choice"] == "no_clear_column":
            self.failure = (
                f"{arm}/{job['object_id']}: no screened {active.phase} through release and retreat"
            )
            self.record(
                "jobs.jsonl", event="failed", time_s=state["sim_time_s"], reason=self.failure, **job
            )
            return Decision("finish", status="failed", reason=self.failure)
        if choice["choice"] not in ("outward", "flat_column"):
            return decision
        delta = np.r_[np.array(choice["xy"]) - landing["xy"], 0.0]
        landing["xy"] = child.context["tile_landing_xy"] = choice["xy"]
        if first:
            posture = choice["regrasp"]
            landing["turns"][1] = posture
            next_move = next(step for step in child.steps[index + 1 :] if step["skill"] == "move")
            next_move["goal"]["positions_rad"] = posture["approach_q"]
        if prelower:
            # Translate at measured height before issuing a new vertical command.
            goal = replace(goal, linear_axis=None, linear_speed_m_s=None)
        pose = goal.pose
        return replace(
            decision,
            goal=replace(
                goal, pose=replace(pose, position_m=(np.array(pose.position_m) + delta).tolist())
            ),
        )

    def empty_path(self, state, arm, waypoints, exempt_object, *, grasp=False):
        """Screen the measured empty-arm joint path before native timed planning."""
        peer = next(other for other in self.bases if other != arm)
        boxes = peer_boxes(self.geometry, state, peer)
        _, _, clear, _, _ = self.geometry.collision_context(state, arm, exempt_object, {})
        robot = state["robots"][arm]
        width = robot["finger_gap"]
        prev = np.asarray(robot["joint_pos"][:7])
        minimum = np.inf
        model = self.geometry.model
        fingers = np.char.find(model.labels.astype(str), "finger") >= 0
        if grasp:
            tile = state["entities"][exempt_object]
            tile_box = np.array([[-np.asarray(tile["half_size"]), tile["half_size"]]])
            tile_rot = np.asarray(tile["rotation"])
        for index, waypoint in enumerate(waypoints):
            q = np.asarray(waypoint)
            for pos in np.linspace(prev, q, max(2, int(np.ceil(max(abs(q - prev)) / 0.04)) + 1)):
                spheres = model.cover(model.transforms(pos, self.geometry.bases[arm], width))
                if grasp:
                    target_local = spheres.copy()
                    target_local[:, :3] = (spheres[:, :3] - tile["position"]) @ tile_rot
                    check = target_local[~fingers] if index == len(waypoints) - 1 else target_local
                    if box_gaps(check, tile_box).min() < 0:
                        return None
                spheres[fingers, 3] += 0.020
                margin = float(box_gaps(spheres, boxes).min())
                if margin < 0 or not clear(pos, width, None, False):
                    return None
                minimum = min(minimum, margin)
            prev = q
        if grasp:
            for opening in np.linspace(width, min(width, 2 * tile["half_size"][1]), 6):
                spheres = model.cover(model.transforms(q, self.geometry.bases[arm], opening))
                spheres[fingers, 3] += 0.020
                margin = float(box_gaps(spheres, boxes).min())
                if margin < 0 or not clear(q, opening, None, False):
                    return None
                minimum = min(minimum, margin)
        return minimum

    def start_ready_return(self, state, arm, reason, margin, *, released=None):
        ready = self.ready_joints[arm]
        goal = dict(joint_names=state["robots"][arm]["joint_names"][:7], positions_rad=ready)
        branch = SkillSequence(
            {"steps": [dict(skill="move", robot_id=arm, goal=goal)]}, task=self.task
        )
        branch.reset(robot_view(state, arm))
        name = self.delivered_by.pop(arm) if released is None else released
        self.jobs[arm] = dict(group="clear_lane", key=name, object_id=name, robot_id=arm)
        self.parallel_branches[arm] = branch
        self.record(
            "clear-lane.jsonl",
            event="return_started",
            t=state["sim_time_s"],
            arm=arm,
            reason=reason,
            extra_margin_m=margin,
            measured_q=state["robots"][arm]["joint_pos"][:7],
            ready_q=ready,
        )

    def projected_exit(self, state, leader, active, arm, item, grip, place):
        # Use the forecast for the first delivery to check the release-to-clear
        # dependency while the next arm is still holding at a safe entry point.
        route = active["delivery_projection"]
        landed = dict(state, robots=dict(state["robots"]), entities=dict(state["entities"]))
        rb = dict(state["robots"][leader])
        landed["robots"][leader] = rb
        name = active["object_id"]
        target = slot_state(state, state["rule"]["slots"][active["slot"]])
        tile = state["entities"][name]
        landed["entities"][name] = dict(
            tile,
            grasped_by=[],
            grasped_by_arms=[],
            rotation=np.eye(3).tolist(),
            orientation_wxyz=[1, 0, 0, 0],
            position=[*route["slot_xy"], target["floor_z"] + tile["half_size"][2]],
        )
        rb.update(joint_pos=route["route_q"][-2], finger_gap=rb["gripper_max_width_m"])
        retreat_q = route["route_q"][-1]
        up = self.empty_path(landed, leader, [retreat_q], name)
        rb["joint_pos"] = retreat_q
        back = self.empty_path(landed, leader, [self.ready_joints[leader]], "table_support")
        exit_boxes = peer_boxes(self.geometry, landed, leader)
        at_exit = delivery_route(self.geometry, landed, arm, item, exit_boxes, grip, place)
        # An intersecting post-release station, or an unverified escape, needs
        # a measured return before admitting another delivery to the shared lane.
        must_yield = up is None or back is None or not at_exit["clear"]
        self.record(
            "clear-lane.jsonl",
            event="projected_exit",
            t=state["sim_time_s"],
            leader=leader,
            arm=arm,
            object_id=item["object_id"],
            slot=item["j"],
            released_rise_margin_m=up,
            return_margin_m=back,
            candidate_clear_at_retreat=at_exit["clear"],
            reserve_return=must_yield,
        )
        return must_yield

    def yield_after_delivery(self, state, free, items, grip, place):
        # Both branches are idle. Test whether moving a specific empty arm
        # actually opens a legal job before consuming time on the moving tray.
        for arm in sorted(free & self.delivered_by.keys()):
            peer = next(other for other in self.bases if other != arm)
            q = np.asarray(state["robots"][arm]["joint_pos"][:7])
            ready = self.ready_joints[arm]
            if (
                peer not in free
                or max(abs(q - ready)) <= 0.05
                or any(arm in grasping_arm_ids(b) for b in state["entities"].values())
            ):
                continue
            # table_support is fixed; all movable tiles remain obstacles.
            margin = self.empty_path(state, arm, [ready], "table_support")
            if margin is None:
                continue
            parked = dict(state, robots=dict(state["robots"]))
            parked["robots"][arm] = dict(state["robots"][arm], joint_pos=ready)
            boxes = peer_boxes(self.geometry, parked, arm)
            for item in items:
                route = delivery_route(self.geometry, parked, peer, item, boxes, grip, place)
                if not route["clear"]:
                    continue
                self.start_ready_return(state, arm, "unblocks " + item["object_id"], margin)
                return True
        return False

    def receive_relay(self, state, free):
        item = self.relay
        name = item["object_id"]
        a, b = "panda", "panda_b"
        if self.jobs or not {a, b} <= free:
            return
        supported = self.task.expert_condition("tile_parked", state, {}, dict(object_id=name))
        if not supported or grasping_arm_ids(state["entities"][name]):
            self.failure = "relay tile lost flat table support or remained held"
            return
        deviation = max(abs(np.asarray(state["robots"][a]["joint_pos"][:7]) - self.ready_joints[a]))
        if deviation > 0.05:
            margin = self.empty_path(state, a, [self.ready_joints[a]], "table_support")
            if margin is None:
                self.failure = "measured relay withdrawal obstructed"
                return
            self.start_ready_return(
                state, a, "after supported relay release", margin, released=name
            )
            return
        grip, place = [z["settings"] for z in self.steps[1]["repeat"]["steps"]]
        route = delivery_route(
            self.geometry,
            state,
            b,
            item,
            peer_boxes(self.geometry, state, a),
            grip,
            place,
            screen_payload=True,
        )
        left = window(self, state, item)
        self.record(
            "relay.jsonl",
            event="receiver_check",
            t=state["sim_time_s"],
            object_id=name,
            supported=supported,
            ready_error_rad=float(deviation),
            remaining_s=left,
            clear=route["clear"],
        )
        if not route["clear"] or duration(state["robots"][b]["joint_pos"], route) >= left:
            self.failure = "measured receiver route or remaining slot window insufficient"
            return
        self.assign(state, b, "rules", item)
        self.jobs[b]["delivery_projection"] = route
        self.relay = None

    def start_relay(self, state, items, grip, place):
        a = "panda"
        inspect = self.steps[0]["repeat"]["steps"]
        template = next(z for z in inspect if z.get("target_query") == "tile_parking")
        for item in sorted(items, key=lambda i: window(self, state, i)):
            name = item["object_id"]
            flat = bind(template, item)
            flat["robot_id"] = a
            plan = select_relay(self, state, item, grip, place, flat["settings"])
            if plan is None:
                continue
            pick = dict(bind(self.steps[1]["repeat"]["steps"][0], item), robot_id=a)
            child = SkillSequence({"steps": [pick, flat]}, task=self.task)
            child.reset(robot_view(state, a))
            child.context["tile_landing_xy"] = plan["xy"]
            self.parallel_branches[a] = child
            self.jobs[a] = dict(
                robot_id=a, object_id=name, group="relay", key=item["key"], slot=item["j"]
            )
            self.relay = dict(item)
            self.record(
                "relay.jsonl",
                event="start",
                t=state["sim_time_s"],
                object_id=name,
                slot=item["j"],
                **plan,
            )
            return True
        return False

    def assign_delivery(self, state, free):
        if self.relay is not None:
            self.receive_relay(state, free)
            return
        if self.return_due is not None:
            arm = self.return_due
            if arm in self.jobs or arm not in free:
                return
            empty = not any(arm in grasping_arm_ids(b) for b in state["entities"].values())
            margin = (
                self.empty_path(state, arm, [self.ready_joints[arm]], "table_support")
                if empty
                else None
            )
            if margin is None:
                self.failure = f"{arm}: measured post-release return is obstructed"
                return
            self.start_ready_return(state, arm, "reserved before peer transfer", margin)
            self.return_due = None
            return
        if any(j["group"] == "clear_lane" for j in self.jobs.values()):
            return
        items = self.candidates(state, "rules")
        if not items or not free or (self.serial and self.jobs):
            return
        if self.delivery_after is not None:
            peer, group, key = self.delivery_after
            if key not in self.done[group]:
                return
            if group == "inspect_tiles":
                if (
                    any(peer in grasping_arm_ids(b) for b in state["entities"].values())
                    or max(
                        abs(
                            np.asarray(state["robots"][peer]["joint_pos"][:7])
                            - self.ready_joints[peer]
                        )
                    )
                    > 0.05
                ):
                    self.failure = f"{peer}: last inspection did not clear the delivery work area"
                    return
            self.delivery_after = None
        if state["sim_time_s"] < self.next_delivery_check:
            return
        grip, place = [s["settings"] for s in self.steps[1]["repeat"]["steps"]]
        choices = []
        results = []
        for arm in sorted(free):
            peer = next(r for r in self.bases if r != arm)
            boxes = peer_boxes(self.geometry, state, peer)
            for item in items:
                route = delivery_route(self.geometry, state, arm, item, boxes, grip, place)
                results.append(
                    dict(
                        arm=arm,
                        object_id=item["object_id"],
                        slot=item["j"],
                        **{k: v for k, v in route.items() if k != "route_q"},
                    )
                )
                if route["clear"]:
                    source = state["entities"][item["object_id"]]["position"]
                    slot = slot_state(state, state["rule"]["slots"][item["j"]])["position"]
                    choices.append(
                        (
                            -slot[1],
                            max(dist(self.bases[arm], source), dist(self.bases[arm], slot)),
                            -route["peer_margin_extra_m"],
                            arm,
                            item["key"],
                            item,
                            route,
                        )
                    )
        if choices:
            _, _, _, arm, _, item, route = min(choices)
            for leader, active in self.jobs.items():
                if active["group"] == "rules" and self.projected_exit(
                    state, leader, active, arm, item, grip, place
                ):
                    self.return_due = leader
                    return
            self.record(
                "delivery-admission.jsonl",
                event="assigned",
                t=state["sim_time_s"],
                selected=[arm, item["object_id"], item["j"]],
                candidates=results,
            )
            self.assign(state, arm, "rules", item)
            self.jobs[arm]["delivery_projection"] = route
            return
        self.record(
            "delivery-admission.jsonl", event="wait", t=state["sim_time_s"], candidates=results
        )
        if self.jobs:
            peer, job = next(iter(self.jobs.items()))
            if job["group"] == "inspect_tiles":
                child = self.parallel_branches[peer]
                goal = dict(child.steps[0]["goal"], positions_rad=self.ready_joints[peer])
                if child.steps[-1].get("goal") != goal:
                    child.steps.append(dict(skill="move", robot_id=peer, goal=goal))
            self.delivery_after = (peer, job["group"], job["key"])
        else:
            if self.yield_after_delivery(state, free, items, grip, place):
                return
            if {"panda", "panda_b"} <= free and self.start_relay(state, items, grip, place):
                return
            # The slots keep moving even when both arms are free.
            self.next_delivery_check = state["sim_time_s"] + 1.0

    def step(self, state, feedback, *, robot_feedback=None, blocked_robot_ids=()):
        free = set(self.bases) - self.jobs.keys() - set(blocked_robot_ids)
        free.difference_update(j["handoff_peer"] for j in self.jobs.values() if "handoff_peer" in j)
        # Both first inspections must clear before either second inspection can
        # reserve the other arm for a handoff.
        first_pair_in_flight = (
            len(self.assignments) == 2
            and all(count == 1 for count in self.assignments.values())
            and bool(self.jobs)
        )
        for item in self.candidates(state, "inspect_tiles"):
            if not free or first_pair_in_flight or (self.serial and self.jobs):
                break
            arm = self.owners[item["object_id"]]
            if arm in free:
                self.assign(state, arm, "inspect_tiles", item)
                if self.failure:
                    return Decision("finish", status="failed", reason=self.failure)
                free.remove(arm)
                free.discard(self.jobs[arm].get("handoff_peer"))
        self.assign_delivery(state, free)
        if self.failure:
            return Decision("finish", status="failed", reason=self.failure)
        decisions = {}
        for arm, child in list(self.parallel_branches.items()):
            if arm in blocked_robot_ids:
                continue
            job = self.jobs[arm]
            if not self.entry_ready(state, arm, job):
                if self.failure:
                    return Decision("finish", status="failed", reason=self.failure)
                decisions[arm] = Decision()
                continue
            self.prepare_regrasp(state, arm, child, job)
            if self.failure:
                return Decision("finish", status="failed", reason=self.failure)
            decision = child.step(robot_view(state, arm), robot_feedback[arm])
            if (
                "lift_peer" in job
                and getattr(child.active, "phase", None) == "lift"
                and isinstance(decision.goal, EEGoal)
                and decision.held == job["object_id"]
            ):
                peer = job["lift_peer"]
                path = future(self.motions[peer], state["robots"][peer], state["sim_time_s"])
                check = loaded_exit(
                    self,
                    state,
                    arm,
                    job,
                    peer,
                    path,
                    state["sim_time_s"],
                    state["robots"][arm]["joint_pos"][:7],
                    child.active.settings.transport_height_m,
                    decision.goal.pose,
                )
                self.record(
                    "loaded-exit.jsonl",
                    t=state["sim_time_s"],
                    arm=arm,
                    object_id=job["object_id"],
                    check=check,
                )
                if check is None:
                    self.failure = f"{arm}: measured held lift or outward route obstructed"
                    return Decision("finish", status="failed", reason=self.failure)
                del job["lift_peer"]
            decision = self.review_turn(state, arm, child, job, decision)
            if child.failure or decision.status == "failed":
                self.failure = (
                    f"{arm}/{job['object_id']}/{child.phase}: {child.failure or decision.reason}"
                )
                self.record(
                    "jobs.jsonl",
                    event="failed",
                    time_s=state["sim_time_s"],
                    reason=self.failure,
                    diagnostics=decision.diagnostics,
                    **job,
                )
            elif decision.action == "finish" and decision.status == "succeeded":
                if job["group"] == "rules":
                    self.delivered_by[arm] = job["object_id"]
                elif job["group"] == "clear_lane":
                    error = max(
                        abs(
                            np.asarray(state["robots"][arm]["joint_pos"][:7])
                            - self.ready_joints[arm]
                        )
                    )
                    empty = not any(arm in grasping_arm_ids(b) for b in state["entities"].values())
                    self.record(
                        "clear-lane.jsonl",
                        event="return_finished",
                        t=state["sim_time_s"],
                        arm=arm,
                        max_joint_error_rad=float(error),
                        empty=empty,
                    )
                    if not empty or error > 0.05:
                        self.failure = f"{arm}: empty-hand return did not reach the ready posture"
                        return Decision("finish", status="failed", reason=self.failure)
                self.done[job["group"]].add(job["key"])
                self.record("jobs.jsonl", event="completed", time_s=state["sim_time_s"], **job)
                del self.jobs[arm], self.parallel_branches[arm]
                decision = Decision()
            decisions[arm] = decision
        self.phase = (
            " | ".join(
                f"{arm} {self.jobs[arm]['object_id']} {child.phase}:{getattr(child.active, 'phase', '')}"
                for arm, child in self.parallel_branches.items()
            )
            or "waiting_for_independent_score"
        )
        if state["sim_time_s"] - self.last_sample >= 0.045 or self.failure:
            self.last_sample = state["sim_time_s"]
            fields = (
                "position",
                "orientation_wxyz",
                "velocity",
                "grasped_by",
                "contact_force_by_robot",
                "support_contact_force_w",
            )
            self.record(
                "tile-state.jsonl",
                t=self.last_sample,
                phase=self.phase,
                jobs=self.jobs,
                revealed=state["inspection"]["revealed_tiles"],
                seated=state["rule_progress"]["completed"],
                visible_digits=state["rule"]["labels"],
                slots=[
                    slot_state(state, binding)["position"] for binding in state["rule"]["slots"]
                ],
                bodies={k: {f: v.get(f) for f in fields} for k, v in state["entities"].items()},
                robots={
                    k: {
                        f: v[f]
                        for f in ("joint_pos", "finger_gap", "hand_position", "hand_quaternion")
                    }
                    for k, v in state["robots"].items()
                },
            )
        return Decision(
            "parallel",
            arms=decisions,
            status="failed" if self.failure else "running",
            reason=self.failure,
        )
