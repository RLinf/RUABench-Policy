"""Measured station assignment and supported relay for the dual cutting cell."""

import json
from math import dist
from pathlib import Path

from ruabench.core.state import grasping_arm_ids
from ruabench.env.planner.kinematics.peer_planning import TimedArms
from ruabench.experts.banana_relay import RelayGeometry
from ruabench.experts.base import Decision
from ruabench.experts.robot_state import robot_view
from ruabench.experts.sequence import SkillSequence


class BananaMotionGuard(TimedArms):
    def cargo(self, motion, robot, entities):
        # Include connected fruit and physically supported bowl contents in the sweep.
        augmented = dict(entities)
        owner = motion.robot.robot_id
        for name in ("banana_left", "banana_right"):
            obj = entities[name]
            mate = "banana_right" if name == "banana_left" else "banana_left"
            bowl_carried = owner in grasping_arm_ids(entities["plate"])
            seam_closed = entities["banana_left"].get("connections", {}).get("cut_seam", False)
            linked = seam_closed and owner in grasping_arm_ids(entities[mate])
            inside = dist(obj["position"][:2], entities["plate"]["position"][:2]) < max(
                entities["plate"]["half_size"][:2]
            )
            above = abs(obj["position"][2] - entities["plate"]["position"][2]) < 0.17
            if not grasping_arm_ids(obj) and (linked or bowl_carried and inside and above):
                augmented[name] = dict(obj, grasped_by=[owner], grasped_by_arms=[owner])
        return super().cargo(motion, robot, augmented)


class BananaScheduler(SkillSequence):
    def record(self, event, **row):
        if self.audit_dir:
            with (Path(self.audit_dir) / "banana-trace.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(event=event, **row)) + "\n")

    def prepare_geometry(self, slot):
        from ruabench.env.planner.kinematics.peer_planning import configure_panda_content

        configure_panda_content(slot.motion.config["python"])
        from ruabench.experts.banana_traffic import SharedTransit

        self.transit = SharedTransit(slot)
        import numpy as np

        from ruabench.env.planner.kinematics.panda_geometry import collider_boxes

        scene = slot.motion.executors[slot.motion.arm_id].scene
        vertices = np.concatenate(
            [
                v
                for group, colliders in scene.collider_meshes.items()
                if scene.part_owners.get(group, group) == "knife"
                for v, _ in colliders
            ]
        )
        self.geometry = RelayGeometry(self.task, collider_boxes(slot.world, self.task), vertices)

    def branch_sequence(self, name, arm, state):
        return SkillSequence(
            {"steps": [dict(s, robot_id=arm) for s in self.recipe(name)]}, task=self.relay_expert
        )

    def step(self, state, feedback, *, robot_feedback=None, blocked_robot_ids=()):
        now = state["sim_time_s"]
        for name, arm in self.ready(state):
            if arm in self.jobs or arm in blocked_robot_ids or self.serial and self.jobs:
                continue
            child = self.branch_sequence(name, arm, state)
            child.reset(robot_view(state, arm))
            self.jobs[arm], self.parallel_branches[arm] = name, child
            self.record("assigned", t=now, arm=arm, job=name)
        decisions = {}
        for arm, child in list(self.parallel_branches.items()):
            if arm in blocked_robot_ids:
                continue
            decision = self.transit.step(self, state, arm, child, robot_feedback[arm])
            job = self.jobs[arm]
            if child.failure or decision.status == "failed":
                self.failure = f"{arm}/{job}/{child.phase}: {child.failure or decision.reason}"
                self.record("failed", t=now, reason=self.failure, diagnostics=decision.diagnostics)
            elif decision.action == "finish" and decision.status == "succeeded":
                self.done.add(job)
                self.record("completed", t=now, job=job, arm=arm)
                del self.jobs[arm], self.parallel_branches[arm]
                decision = Decision()
            decisions[arm] = decision
        self.phase = (
            " | ".join(
                f"{arm} {self.jobs[arm]} {child.phase}:{getattr(child.active, 'phase', '')}"
                for arm, child in self.parallel_branches.items()
            )
            or "waiting_for_score"
        )
        if now - self.last_sample >= 0.095 or self.failure:
            self.last_sample = now
            fields = (
                "position",
                "orientation_wxyz",
                "velocity",
                "grasped_by",
                "contact_force_by_robot",
                "support_contact_n",
            )
            self.record(
                "sample",
                t=now,
                phase=self.phase,
                jobs=self.jobs,
                cutting=self.task.state_fields(),
                objects={
                    n: {k: o.get(k) for k in fields}
                    for n, o in state["entities"].items()
                    if n
                    in (
                        "plate",
                        "knife",
                        "banana_left",
                        "banana_right",
                        "infeed_plate",
                        "outfeed_plate",
                        "apple0",
                        "apple1",
                    )
                },
            )
        return Decision(
            "parallel",
            arms=decisions,
            status="failed" if self.failure else "running",
            reason=self.failure,
        )
