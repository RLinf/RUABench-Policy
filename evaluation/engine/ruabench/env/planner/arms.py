"""One named-arm executor set for single- and multi-arm control frames."""

from ruabench.core.state import for_arm
from ruabench.core.types import GripperGoal, JointGoal, finite_tuple, ordered_positions


class ArmScenes:
    def __init__(self, executors):
        self.executors = executors

    def observe_support_contacts(self, state):
        for name, executor in self.executors.items():
            if executor.scene is not None:
                executor.scene.observe_support_contacts(for_arm(state, name))

    @property
    def timings(self):
        return {
            name: getattr(executor.scene, "timings", None)
            for name, executor in self.executors.items()
        }


class ArmMotion:
    """Apply named commands before a shared physics tick; omitted arms retain targets.

    Each arm keeps the existing MotionExecutor and planner. This routes control
    frames; it does not turn separate planners into a joint trajectory planner.
    """

    def __init__(self, executors, *, recover_per_arm=False):
        if not executors:
            raise ValueError("arm motion requires at least one arm")
        self.executors = executors
        self.arm_id = next(iter(executors))
        self.recover_per_arm = recover_per_arm
        self._scenes = ArmScenes(executors)
        self.failure = None
        self._arm_view_cache = None

    def _views_for(self, state):
        """Reuse read-only per-arm views when update() and feedback() inspect the same snapshot."""
        entities = state.get("entities")
        robots = state.get("robots")
        token = (
            id(state),
            state.get("sim_time_s"),
            id(robots),
            id(entities),
            len(entities) if isinstance(entities, dict) else None,
        )
        cached = self._arm_view_cache
        if cached is not None and cached[0] == token and cached[1] is state:
            return cached[2]
        views = {name: for_arm(state, name) for name in self.executors}
        self._arm_view_cache = (token, state, views)
        return views

    def __getattr__(self, name):
        # Legacy single-arm trajectory/agent entry points use the primary arm.
        return getattr(self.executors[self.arm_id], name)

    @property
    def scene(self):
        return (
            next(iter(self.executors.values())).scene if len(self.executors) == 1 else self._scenes
        )

    @property
    def sequence(self):
        return sum(executor.sequence for executor in self.executors.values())

    @property
    def error(self):
        return self.failure or next(
            (
                f"{name}: {executor.error}"
                for name, executor in self.executors.items()
                if executor.status == "failed"
            ),
            None,
        )

    @property
    def status(self):
        if self.error:
            return "failed"
        states = {executor.status for executor in self.executors.values()}
        for status in ("planning", "executing", "gripping"):
            if status in states:
                return status
        return "succeeded" if "succeeded" in states else "idle"

    def validate_frame(self, commands):
        if set(commands) - self.executors.keys():
            raise ValueError("control frame names an unconfigured arm")
        for name, decision in commands.items():
            if decision.goal is not None and decision.goal.robot_id != name:
                raise ValueError("control frame goal belongs to a different arm")
            if decision.action == "setpoint":
                self._validate_setpoint(self.executors[name], decision)

    @staticmethod
    def _validate_setpoint(executor, decision):
        goal = decision.goal
        if not isinstance(goal, JointGoal):
            raise ValueError("expert setpoints require a joint goal")
        if executor.status in {"planning", "executing", "gripping"}:
            raise RuntimeError("expert setpoint cannot interrupt an active motion")
        robot = executor.robot
        ordered_positions(
            goal.joint_names, goal.positions_rad, robot.joint_names, robot.joint_limits
        )
        width = decision.gripper_width_m
        if width is not None:
            GripperGoal(goal.robot_id, width)
            if width > robot.gripper_max_width_m:
                raise ValueError("gripper width exceeds robot limit")
        effort = decision.gripper_closing_effort_n
        if effort is not None and not 0 <= finite_tuple((effort,))[0] <= robot.model.get(
            "gripper_effort_limit", 20
        ):
            raise ValueError("additional finger closing effort exceeds robot limit")

    def submit(self, goal, state, **kwargs):
        if goal.robot_id not in self.executors:
            raise ValueError(f"unknown arm: {goal.robot_id}")
        self._arm_view_cache = None
        return self.executors[goal.robot_id].submit(goal, for_arm(state, goal.robot_id), **kwargs)

    def update(self, state):
        views = self._views_for(state)
        for name, executor in self.executors.items():
            executor.update(views[name])

    def step_joint_target(self, now):
        """Advance high-frequency joint trajectory targets for every arm on inner physics substeps."""
        for executor in self.executors.values():
            executor.step_joint_target(now)

    def feedback(self, state):
        views = self._views_for(state)
        return {name: executor.feedback(views[name]) for name, executor in self.executors.items()}

    def cancel_failed(self, *, reason=None):
        """Drop only the arms whose planner rejected the goal."""
        for executor in self.executors.values():
            if executor.status == "failed":
                executor.cancel(reason=reason)
        self.failure = None

    def cancel(self, **kwargs):
        for executor in self.executors.values():
            executor.cancel(**kwargs)
        if kwargs.get("reason") == "reset":
            self.failure = None
            self._arm_view_cache = None

    def statistics(self):
        if len(self.executors) == 1:
            return next(iter(self.executors.values())).statistics()
        return {
            "coordination": "named_control_frames",
            "arms": {name: executor.statistics() for name, executor in self.executors.items()},
        }


class ArmWorld:
    def __init__(self, world, arm_id):
        self.world = world
        self.robot = world.robots[arm_id]

    def __getattr__(self, name):
        return getattr(self.world, name)
