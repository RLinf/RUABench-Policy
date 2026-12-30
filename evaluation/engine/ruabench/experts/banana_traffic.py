"""Admission of loaded cross-station motions before the native timed trajectory guard."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ruabench.core.state import grasping_arm_ids
from ruabench.core.types import EEGoal


def transform_balls(pose, spheres):
    centers = np.asarray(spheres)[:, :3] @ pose[:3, :3].T + pose[:3, 3]
    return np.column_stack((centers, np.asarray(spheres)[:, 3]))


def separation(a, b):
    return float(np.min(cdist(a[:, :3], b[:, :3]) - a[:, 3, None] - b[:, 3]))


def blend_pose(a, b, fraction):
    pose = np.eye(4)
    start = Rotation.from_matrix(a[:3, :3])
    change = (start.inv() * Rotation.from_matrix(b[:3, :3])).as_rotvec()
    pose[:3, :3] = (start * Rotation.from_rotvec(fraction * change)).as_matrix()
    pose[:3, 3] = (1 - fraction) * a[:3, 3] + fraction * b[:3, 3]
    return pose


class SharedTransit:
    def __init__(self, slot):
        self.slot = slot
        self.pending = {}
        self.waits = {}

    def geometry(self, state, arm):
        from ruabench.env.planner.kinematics.panda_collision import cover, labels, transforms
        from ruabench.env.planner.kinematics.peer_planning import matrix
        from ruabench.experts.banana_relay import joints

        robot = state["robots"][arm]
        base = self.slot.expert.safety.base[arm]
        hand = matrix(robot["hand_position"], robot["hand_quaternion"])
        q = joints(robot)

        def arm_cloud(angles):
            fk = transforms(angles, base, robot["finger_gap"])
            balls = cover(fk)
            balls[np.char.find(labels.astype(str), "finger") >= 0, 3] += 0.020
            return fk["panda_hand"], balls

        _, body = arm_cloud(q)
        gripper = np.isin(labels, ["panda_hand", "panda_leftfinger", "panda_rightfinger"])
        local = [transform_balls(np.linalg.inv(hand), body[gripper])]
        obj = state["entities"]
        held = [name for name in ("plate", "knife") if arm in grasping_arm_ids(obj[name])]
        for n, mate in (("banana_left", "banana_right"), ("banana_right", "banana_left")):
            if arm in grasping_arm_ids(obj[n]):
                held.append(n)
                if obj["banana_left"].get("connections", {}).get("cut_seam") and mate not in held:
                    held.append(mate)
        held = list(dict.fromkeys(held))
        if "plate" in held:
            for name in ("banana_left", "banana_right"):
                fruit = obj[name]
                inside = np.linalg.norm(
                    np.subtract(fruit["position"][:2], obj["plate"]["position"][:2])
                ) < max(obj["plate"]["half_size"][:2])
                if fruit.get("support_contact_n", {}).get("plate", 0) > 0.01 or (
                    inside and abs(fruit["position"][2] - obj["plate"]["position"][2]) < 0.17
                ):
                    held.append(name)
        for name in held:
            item = obj[name]
            spheres = self.slot.motion.executors[arm].scene.covers.get(name)
            if spheres is None:
                from ruabench.env.planner.curobo import box_spheres

                half = item["half_size"]
                spheres = box_spheres([-v for v in half], half)
            object_pose = matrix(item["position"], item["orientation_wxyz"])
            local.append(transform_balls(np.linalg.solve(hand, object_pose), spheres))
        return hand, np.vstack(local), arm_cloud, held

    def evaluate(self, state, arm, goal):
        from ruabench.env.planner.kinematics.peer_planning import future, interp, matrix

        peer = next(k for k in self.slot.motion.executors if k != arm)
        now = state["sim_time_s"]
        start, cargo, _, held = self.geometry(state, arm)
        other_start, other_cargo, other_fk, other_held = self.geometry(state, peer)
        target = matrix(goal.pose.position_m, goal.pose.orientation_wxyz)
        peer_motion = self.slot.motion.executors[peer]
        path = future(peer_motion, state["robots"][peer], now)
        angle = Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).magnitude()
        travel = np.linalg.norm(target[:3, 3] - start[:3, 3])
        # Estimated pre-plan arrival is used for dispatch only. Once a plan exists,
        # TimedArms uses both actual time-parameterized trajectories every physics step.
        duration = (
            max(0.08, travel / (goal.linear_speed_m_s or 0.25), angle / 1.5) * goal.time_scale
        )
        samples = np.linspace(now, now + duration, max(3, int(np.ceil(duration / 0.10)) + 1))
        poses = interp(path, samples)
        nearest = 99.0
        conflict_at = None
        _, current_arm = other_fk(poses[0])
        current_peer = np.vstack((current_arm, transform_balls(other_start, other_cargo)))
        goal_gap = separation(transform_balls(target, cargo), current_peer)
        for t, q in zip(samples, poses):
            f = min(1.0, max(0.0, (t - now) / duration))
            own = transform_balls(blend_pose(start, target, f), cargo)
            h, whole_arm = other_fk(q)
            other = np.vstack((whole_arm, transform_balls(h, other_cargo)))
            gap = separation(own, other)
            if gap < nearest:
                nearest, conflict_at = gap, float(t)
        return dict(
            peer=peer,
            payload=held,
            peer_payload=other_held,
            goal_gap_m=goal_gap,
            predicted_gap_m=nearest,
            closest_time_s=conflict_at,
            estimated_arrival_s=now + duration,
            peer_status=peer_motion.status,
            peer_command=peer_motion.sequence,
            peer_path_samples=len(path[0]),
        )

    def step(self, scheduler, state, arm, child, feedback, *, preserve_pending_pose=False):
        from dataclasses import replace

        from ruabench.experts.banana_relay import body, hand
        from ruabench.experts.base import Decision
        from ruabench.experts.robot_state import robot_view

        now = state["sim_time_s"]
        pending = self.pending.get(arm)
        if pending is None:
            decision = child.step(robot_view(state, arm), feedback)
            if decision.action != "submit" or not isinstance(decision.goal, EEGoal):
                return decision
            if hasattr(scheduler, "traffic_payload"):
                name = scheduler.traffic_payload(state, arm, child)
                if name is None:
                    return decision
            else:
                job = scheduler.jobs[arm]
                stage = getattr(child.active, "config", {}) or {}
                bowl_entry = job == "park" and getattr(child.active, "operation", None) == "place"
                knife_entry = job == "supply" and (
                    stage.get("target_query") == "relay_hover"
                    or getattr(child.active, "operation", None) == "place"
                )
                if not (bowl_entry or knife_entry) or not {"park", "supply"}.issubset(
                    scheduler.jobs.values()
                ):
                    return decision
                name = "plate" if bowl_entry else "knife"
            if arm not in grasping_arm_ids(state["entities"][name]):
                return decision
            desired = decision.goal.pose.compose(hand(state["robots"][arm]).inverse()).compose(
                body(state["entities"][name])
            )
        else:
            decision, name, desired, began, last = pending
            if now - last < 0.045:
                return Decision()
            if arm not in grasping_arm_ids(state["entities"][name]):
                return Decision(
                    "finish", status="failed", reason=f"{arm} lost {name} during shared-area yield"
                )
            if not preserve_pending_pose:
                goal = desired.compose(body(state["entities"][name]).inverse()).compose(
                    hand(state["robots"][arm])
                )
                decision = replace(decision, goal=replace(decision.goal, pose=goal))
        proof = self.evaluate(state, arm, decision.goal)
        # The native solver rejects a goal occupied by the peer at submission.
        # The timed projection also catches a peer that moves into the corridor.
        clear = min(proof["goal_gap_m"], proof["predicted_gap_m"]) >= 0.040
        if clear:
            start = self.waits.pop(arm, None)
            scheduler.record(
                "transit_admitted",
                t=now,
                arm=arm,
                wait_s=now - start if start is not None else 0.0,
                **proof,
            )
            self.pending.pop(arm, None)
            return decision
        began = self.waits.setdefault(arm, now)
        self.pending[arm] = (decision, name, desired, began, now)
        scheduler.record("transit_yield", t=now, arm=arm, wait_s=now - began, **proof)
        if now - began > 3.0:
            return Decision(
                "finish",
                status="failed",
                reason=f"{arm}/{name}: no shared-area clearance within 3 sim s",
            )
        return Decision()
