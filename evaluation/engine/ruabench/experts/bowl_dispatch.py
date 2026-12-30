"""State-driven transport assignments for the two Panda bowl cell."""

import os
from copy import deepcopy
from math import ceil, dist, pi

import numpy as np
from scipy.spatial.distance import cdist

from ruabench.core.state import grasping_arm_ids
from ruabench.core.types import JointGoal
from ruabench.experts.base import Decision
from ruabench.experts.bowl_pickup_window import pickup_window
from ruabench.experts.robot_state import robot_view
from ruabench.experts.sequence import SkillSequence, bind
from ruabench.task.shared.assembly import touching


class BowlScheduler(SkillSequence):
    def prepare_geometry(self, slot):
        from ruabench.env.planner.kinematics.peer_planning import configure_panda_content

        configure_panda_content(slot.motion.config["python"])

    def reset(self, state):
        super().reset(state)
        self.parallel_branches = {}
        self.jobs = {}
        self.history = []
        self.withdrawals = {}
        self.park_q = {
            r: tuple(float(q) for q in state["robots"][r]["joint_pos"][:7]) for r in state["robots"]
        }
        self.serial = os.environ.get("RUABENCH_BOWL_SERIAL_REFERENCE") == "1"
        self.priority = tuple(sorted(state["robots"]))
        self.safety = None

        upstream, downstream = sorted(
            self.priority,
            key=lambda arm: next(
                e.position[1] for e in self.task.definitions if e.entity_id == arm
            ),
        )
        order = sorted(
            ("part0", "part1", "part2"), key=lambda name: state["entities"][name]["position"][1]
        )
        self.small_between = order[1] == "part2"
        if self.small_between:
            self.owners = {order[0]: upstream, order[2]: downstream}
            self.owners["part2"] = self.owners["part0"]
        else:
            holder, builder = (
                (upstream, downstream) if order[0] == "part2" else (downstream, upstream)
            )
            self.owners = {"part2": holder, "part0": builder, "part1": builder}
        self.history.append(dict(event="feed_order", order=order, owners=self.owners.copy()))

    def _available(self, state):
        stable = [self.task.seated_now(state, i) for i in range(3)]
        busy = {job["bowl"] for job in self.jobs.values()}
        for i in range(3):
            name = f"part{i}"
            owner = self.owners[name]
            if stable[i] or name in busy or grasping_arm_ids(state["entities"][name]):
                continue
            if not touching(state, self.task.paths[name], self.task.paths["conveyor"]):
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
            # Cross-arm placement always waits for the previous layer's owner
            # to leave, even when that layer settled before the incoming pick.
            direct = i == 0 or (all(stable[:i]) and owner == self.owners[f"part{i - 1}"])
            yield name, owner, direct

    def _hold_point(self, state, arm, name):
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
            (j["stage_xy"], shapes[j["bowl"]]) for j in self.jobs.values() if j.get("stage_xy")
        )
        x0, x1, y0, y1 = self.task.stage_bounds(state, "table_support")
        options = []
        for ix in range(ceil((x1 - x0) / 0.035)):
            for iy in range(ceil((y1 - y0) / 0.035)):
                xy = (x0 + (ix + 0.5) * 0.035, y0 + (iy + 0.5) * 0.035)
                if not self.task.staging_fits(state, name, xy, margin=0.015):
                    continue
                reach = dist(base[:2], xy)
                if reach > 0.65 or any(dist(xy, p) < shapes[name] + r + 0.045 for p, r in occupied):
                    continue
                peer_clearance = min(dist(xy, p) for p in other_hands)
                if peer_clearance < 0.27:
                    continue
                cost = (
                    dist(xy, obj)
                    + 0.35 * dist(xy, hand)
                    + 1.5 * abs(xy[1] - base[1])
                    + abs(reach - 0.40)
                    - 0.25 * min(peer_clearance, 0.55)
                )
                options.append((cost, xy))
        return min(options)[1] if options else None

    def _nesting_grasp(self):
        return next(step for step in self.steps[1]["repeat"]["steps"] if step["skill"] == "grasp")

    def _assign(
        self, state, arm, name, source, nest, stage_xy, approach_clearance=None, held_job=None
    ):
        i = int(name[4:])
        destination = "carrier5" if nest else "table_support"
        item = dict(
            object_id=name,
            target_id=destination,
            i=i,
            j=0,
            source_id=source,
            stage_id=source,
            nest_support_id="carrier5" if i == 0 else f"part{i - 1}",
        )
        group = self.steps[1 if nest else 0]["repeat"]["steps"]
        # A staged assignment may become a direct nest while still held.
        # Choose the tapered-rim grasp before pickup, independent of destination.
        group = [self._nesting_grasp() if step.get("skill") == "grasp" else step for step in group]
        steps = [bind(deepcopy(step), item) for step in group if step["skill"] != "wait"]
        obj = state["entities"][name]
        # Use the rim closest to the robot base in X. Mirror the entire grasp
        # (rim anchor and tool orientation), including the tilted nesting grasp.
        base = next(e.position for e in self.task.definitions if e.entity_id == arm)
        anchor = obj["grasp_position"]
        radial = [anchor[k] - obj["position"][k] for k in range(2)]
        turn = pi if (base[0] - obj["position"][0]) * radial[0] < 0 else 0.0
        if held_job is not None:
            turn = held_job["rim_turn_rad"]
        for step in steps:
            step["robot_id"] = arm
            settings = step["settings"] = dict(step["settings"])
            if step["skill"] == "grasp" and approach_clearance is not None:
                settings["approach_clearance_m"] = approach_clearance
            if not nest and step["skill"] == "place":
                settings.update(descent_linear_axis=None, allow_free_contact_placement=True)
            if turn:
                settings["world_grasp_offset_m"] = [-2 * radial[0], -2 * radial[1], 0.0]
                settings["gripper_yaw_rad"] += turn
                if "grasp_orientation_wxyz" in settings:
                    w, x, y, z = settings["grasp_orientation_wxyz"]
                    settings["grasp_orientation_wxyz"] = [-z, -y, x, w]
        child = SkillSequence({"steps": steps}, task=self.task)
        child.reset(robot_view(state, arm))
        if held_job is not None:
            if arm not in grasping_arm_ids(obj):
                raise ValueError("continued placement requires a measured grasp")
            # Validate the whole grasp/place recipe, then resume at the place
            # step using the same measured grasp from the preceding branch.
            child.frames[0]["index"] = next(
                i for i, step in enumerate(child.steps) if step["skill"] == "place"
            )
        child.context["stage_xy"] = stage_xy
        self.parallel_branches[arm] = child
        self.jobs[arm] = dict(
            arm=arm,
            bowl=name,
            source=source,
            target=destination if nest else "hold_above_table",
            stage_xy=stage_xy,
            assigned_s=state["sim_time_s"],
            rim_turn_rad=turn,
        )
        if held_job is not None:
            self.jobs[arm].update(
                assigned_s=held_job["assigned_s"],
                retained_grasp=True,
                handoff_gaps_m=held_job.get("handoff_gaps_m"),
            )
        self.history.append(dict(self.jobs[arm], event="retargeted" if held_job else "assigned"))

    def _held_route(self, state, arm, child):
        job = self.jobs[arm]
        if job["target"] != "hold_above_table":
            return None
        phase = getattr(child.active, "phase", None)
        if phase not in ("transfer", "lower"):
            return None
        name = job["bowl"]
        body = state["entities"][name]
        if arm not in grasping_arm_ids(body):
            self.failure = f"{arm} lost {name} before receiver handoff"
            return Decision("finish", status="failed", reason=self.failure)
        if not job.get("waiting_for_support"):
            if phase == "transfer" and dist(body["position"][:2], job["stage_xy"]) > 0.045:
                return None
            if body["position"][2] < state["entities"]["table_support"]["position"][2] + 0.12:
                self.failure = "held bowl below transport clearance"
                return Decision("finish", status="failed", reason=self.failure)
            job["waiting_for_support"] = True
            self.history.append(dict(job, event="holding_for_stack", t=state["sim_time_s"]))
        if not all(self.task.seated_now(state, i) for i in range(int(name[4:]))):
            return Decision()
        peer = next(r for r in state["robots"] if r != arm)
        transfer = self.withdrawals.setdefault(peer, dict(incoming=arm, bowl=name, sent=False))
        if not transfer.get("clear"):
            job["waiting_for_clearance"] = True
            return Decision()
        del self.withdrawals[peer]
        self._assign(state, arm, name, job["source"], True, None, held_job=job)
        return Decision()

    def _receiver_gaps(self, state, outgoing, incoming, bowl):
        from ruabench.env.planner.kinematics.panda_collision import cover, labels, transforms

        def envelope(r):
            model = next(e for e in self.task.definitions if e.entity_id == r)
            base = np.eye(4)
            base[:3, 3] = model.position
            rob = state["robots"][r]
            spheres = cover(transforms(rob["joint_pos"][:7], base, rob["finger_gap"]))
            spheres[np.char.find(labels.astype(str), "finger") >= 0, 3] += 0.04
            return spheres

        peer, holder = envelope(outgoing), envelope(incoming)
        arm_gap = np.min(cdist(peer[:, :3], holder[:, :3]) - peer[:, 3, None] - holder[:, 3])
        item = state["entities"][bowl]
        start = np.asarray(item["position"])
        end = np.array(state["entities"]["carrier5"]["position"])
        end[2] = max(end[2], start[2])
        # Enclose the complete bowl including the bottom-origin offset.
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
        if incoming not in self.jobs or self.jobs[incoming]["bowl"] != name:
            del self.withdrawals[arm]
            return Decision()
        if arm in self.jobs or any(arm in grasping_arm_ids(b) for b in state["entities"].values()):
            return None
        rob = state["robots"][arm]
        q = self.park_q[arm]
        if max(abs(a - b) for a, b in zip(rob["joint_pos"][:7], q)) > 0.015:
            if not transition["sent"]:
                transition["sent"] = True
                self.history.append(dict(event="withdraw", arm=arm, t=state["sim_time_s"]))
                return Decision("submit", goal=JointGoal(arm, tuple(rob["joint_names"][:7]), q))
            return Decision()
        if transition["sent"] and feedback.status != "succeeded":
            return Decision()
        if not transition.get("clear"):
            gaps = self._receiver_gaps(state, arm, incoming, name)
            if min(gaps) > 0.04:
                transition["clear"] = True
                self.jobs[incoming]["handoff_gaps_m"] = gaps
                self.history.append(
                    dict(event="receiver_clear", arm=arm, gaps_m=gaps, t=state["sim_time_s"])
                )
        return Decision()

    def step(self, state, feedback, *, robot_feedback=None, blocked_robot_ids=()):
        free = [
            r
            for r in self.priority
            if r not in self.jobs and r not in self.withdrawals and r not in blocked_robot_ids
        ]
        for name, arm, nest in self._available(state):
            if arm not in free or (self.serial and self.jobs):
                continue
            base = next(e.position for e in self.task.definitions if e.entity_id == arm)
            grasp = self._nesting_grasp()
            settings = {**grasp["settings"], **grasp.get("settings_by_object", {}).get(name, {})}
            clearance = pickup_window(state, arm, name, base, settings)
            if not clearance:
                continue
            xy = None if nest else self._hold_point(state, arm, name)
            if nest or xy is not None:
                self._assign(state, arm, name, "conveyor", nest, xy, clearance)
                free.remove(arm)
        decisions = {}
        for arm, child in list(self.parallel_branches.items()):
            if arm in blocked_robot_ids:
                continue
            route = self._held_route(state, arm, child)
            if route is not None:
                decisions[arm] = route
                continue
            decision = child.step(robot_view(state, arm), robot_feedback[arm])
            # Only use the transfer leg of the tabletop recipe to reach an
            # overhead waiting pose. Never submit its lower/open action.
            if (
                self.jobs[arm]["target"] == "hold_above_table"
                and getattr(child.active, "phase", None) == "lower"
            ):
                decision = Decision()
            if child.failure or decision.status == "failed":
                self.failure = f"{arm}/{self.jobs[arm]['bowl']}/{child.phase}: {child.failure or decision.reason}"
            if decision.action == "finish" and decision.status == "succeeded":
                self.history.append(
                    dict(self.jobs.pop(arm), event="finished", end_s=state["sim_time_s"])
                )
                del self.parallel_branches[arm]
                decision = Decision()
            decisions[arm] = decision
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
        return Decision(
            "parallel",
            arms=decisions,
            status="failed" if self.failure else "running",
            reason=self.failure,
        )
