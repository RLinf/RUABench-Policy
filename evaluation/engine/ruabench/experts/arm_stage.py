"""A stage combines per-arm skills into one control frame on the task clock."""

from ruabench.core.state import for_arm
from ruabench.experts.base import Decision


class ArmStage:
    multi_arm = True

    def __init__(self, specification, parent):
        self.parent = parent
        self.lanes = parent.arm_stage_lanes(specification)

    def reset(self, state, *, item=None):
        if set(self.lanes) - state.get("robots", {}).keys():
            raise ValueError("expert stage names an unconfigured arm")
        self.started_s = state["sim_time_s"]
        self.finished = set()
        factory = getattr(self.parent.task, "expert_stage_recovery", None)
        self.recovery = factory() if factory is not None else None
        for name, lane in self.lanes.items():
            lane.reset(for_arm(state, name), item=item)
            lane.arm_contexts = self.parent.arm_contexts

    def step(self, state, feedback):
        commands = {}
        for name, lane in self.lanes.items():
            if name in self.finished:
                continue
            arm_feedback = feedback[name]
            decision = lane.step(for_arm(state, name), arm_feedback)
            planner_failed = getattr(arm_feedback, "status", None) == "failed"
            if lane.failure or decision.status == "failed" or planner_failed:
                if self.recovery is not None and self.recovery.resume(
                    name, lane, state, decision, planner_failed=planner_failed
                ):
                    continue
                reason = (
                    lane.failure
                    or decision.reason
                    or getattr(arm_feedback, "error", None)
                    or "plan_rejected"
                )
                return Decision(reason=f"{name}: {reason}", status="failed")
            if decision.action == "finish":
                self.finished.add(name)
            else:
                commands[name] = decision
        return Decision(
            arms=commands,
            status="succeeded" if len(self.finished) == len(self.lanes) else "running",
        )

    def recover_motion_failure(self, state, feedback):
        if not getattr(self.parent.task, "expert_recover_per_arm", False):
            if self.recovery is not None:
                return Decision("cancel", reason="skip_unreachable_plan")
            return None
        commands = {}
        for name, lane in self.lanes.items():
            if name in self.finished or feedback[name].status != "failed":
                continue
            retry = lane.recover_motion_failure(for_arm(state, name), feedback[name])
            if retry is None or retry.action != "cancel":
                return None
            commands[name] = retry
        return Decision(arms=commands) if commands else None
