"""Commands and outcomes returned by expert skills."""

from dataclasses import dataclass

from ruabench.core.types import MotionGoal


@dataclass(frozen=True)
class Decision:
    action: str = "wait"
    goal: MotionGoal | None = None
    gripper_width_m: float | None = None
    contacts: tuple = ()
    held: str | None = None
    reason: str | None = None
    status: str = "running"
    tool_command: tuple[str, float, float] | None = None
    gripper_closing_effort_n: float | None = None
    arrival_time_s: float | None = None
    diagnostics: dict | None = None
    arms: dict[str, "Decision"] | None = None
