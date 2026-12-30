"""Press a released brick from above when the neighboring brick blocks the jaw."""

from math import cos, radians, sin

from ruabench.core.types import EEGoal, Pose
from ruabench.experts.base import Decision, Skill
from ruabench.experts.slow_press import SlowPressSettings
from ruabench.task.lego_pyramid_dimensions import BODY_HEIGHT_M, STUD_HEIGHT_M

HALF_PITCH = radians(35)
PRESS_ORIENTATION = (cos(HALF_PITCH), 0.0, sin(HALF_PITCH), 0.0)


class LegoPress(Skill):
    def __init__(self, step, sequence):
        self.name = step["target_id"]
        self.site = step.get("assembly_site")
        self.settings = SlowPressSettings(**step["settings"])
        self.task = sequence.task
        self.until = lambda state: sequence.condition(step["until"], state)

    def reset(self, state):
        super().reset(state)
        self.phase = "approach"
        self.retries = 0
        position = state["entities"][self.name]["position"]
        tip = Pose((0.0, 0.0, 0.0), PRESS_ORIENTATION).apply(
            (self.settings.fingertip_offset_m, 0.0, 0.0)
        )
        press = self.task._press_point(state, self.site or self.name)
        self.xy = (press[0] - tip[0], press[1] - tip[1])
        self.tool_height = BODY_HEIGHT_M / 2 + STUD_HEIGHT_M - tip[2]
        self.start_z = position[2] + self.tool_height + self.settings.approach_height_m

    def complete(self, state):
        return self.phase == "done" or (self.phase == "approach" and self.until(state))

    def contact_complete(self, state, feedback):
        if self.phase != "press":
            return False
        contacts = state["entities"][self.name].get("contact_force_n") or {}
        force = max(contacts.get("left_finger_n", 0.0), contacts.get("right_finger_n", 0.0))
        return force >= 0.50 or (force >= self.settings.contact_force_n and self.until(state))

    def _motion(self, state, z, *, axis=None, speed=None):
        robot = state["robot"]
        self.command_phase = self.phase
        return Decision(
            "submit",
            EEGoal(
                robot["robot_id"],
                Pose((*self.xy, z), PRESS_ORIENTATION),
                robot["tool_frame"],
                axis,
                speed,
            ),
            contacts=((self.name, tuple(robot["finger_links"])),),
            gripper_width_m=0.002,
        )

    def advance(self, state, *, feedback):
        if self.phase == "approach":
            if feedback.matches_phase and feedback.arrived:
                self.phase = "press"
                return Decision()
            return self._motion(state, self.start_z)
        if self.phase == "press":
            if feedback.matches_phase and feedback.contact_arrived:
                self.phase = "settle"
                self.contact_time = state["sim_time_s"]
                return Decision()
            if feedback.matches_phase and feedback.arrived:
                if self.until(state):
                    self.phase = "retreat"
                else:
                    self.failure = f"{self.name} failed to engage during the axial press"
                return Decision()
            if self.site is None:
                target, _ = self.task._seat_target(state, self.name)
            else:
                target = self.task.expert_target("brick_site", state, {}, {"object_id": self.site})[
                    "position"
                ]
            z = target[2] + self.tool_height - self.settings.stroke_m
            return self._motion(state, z, axis="z", speed=self.settings.speed_m_s)
        if self.phase == "settle":
            if self.until(state):
                self.phase = "retreat"
            elif state["sim_time_s"] - self.contact_time > 0.35:
                if self.retries >= 2:
                    self.failure = f"{self.name} jammed before the studs engaged"
                else:
                    self.retries += 1
                    self.phase = "unload"
            return Decision()
        if self.phase == "unload":
            if feedback.matches_phase and feedback.arrived:
                self.phase = "verify_unloaded"
                self.contact_time = state["sim_time_s"]
                return Decision()
            return self._motion(state, self.start_z, axis="z")
        if self.phase == "verify_unloaded":
            if self.until(state):
                self.phase = "retreat"
            elif state["sim_time_s"] - self.contact_time >= 1.0:
                press = self.task._press_point(state, self.site or self.name)
                tip = Pose((0.0, 0.0, 0.0), PRESS_ORIENTATION).apply(
                    (self.settings.fingertip_offset_m, 0.0, 0.0)
                )
                self.xy = (press[0] - tip[0], press[1] - tip[1])
                self.phase = "approach"
            return Decision()
        if feedback.matches_phase and feedback.arrived:
            self.phase = "done"
            return Decision()
        return self._motion(state, self.start_z + self.settings.retreat_height_m, axis="z")


def lego_press(step, sequence):
    return LegoPress(step, sequence)
