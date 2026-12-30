"""Loose-lid tea service. Only measured poses and contacts enter the scorer."""

from dataclasses import replace
from math import acos, degrees, exp, pi, radians, sin

from ruabench.core.geom import xy_distance
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.dexterous import pose
from ruabench.task.shared.domain.dex_tea_shared import CAPACITY as CAPACITY
from ruabench.task.shared.domain.dex_tea_shared import CUP_RADIUS as CUP_RADIUS
from ruabench.task.shared.domain.dex_tea_shared import CUP_RIM as CUP_RIM
from ruabench.task.shared.domain.dex_tea_shared import CUPS as CUPS
from ruabench.task.shared.domain.dex_tea_shared import LID_SEAT as LID_SEAT
from ruabench.task.shared.domain.dex_tea_shared import POT_DEPTH as POT_DEPTH
from ruabench.task.shared.domain.dex_tea_shared import POT_RADIUS as POT_RADIUS
from ruabench.task.shared.domain.dex_tea_shared import SPOUT as SPOUT
from ruabench.task.shared.domain.dex_tea_shared import holding_handle as holding_handle
from ruabench.task.shared.domain.dex_tea_shared import pressing_lid as pressing_lid
from ruabench.task.shared.domain.dex_tea_shared import service_grip as service_grip
from ruabench.task.shared.domain.dx_common import sample_xy_jitter
from ruabench.task.shared.liquids import cylindrical_retained_capacity_ml, ray_enters_cylinder
from ruabench.task.shared.subtask_score import fraction, measured_progress


class TeaTask(ContinuousTask):
    task_id = "DX-TEA-01"
    use_paired_state_snapshot = True
    instruction = "Hold the teapot handle with the right hand. Press the loose lid with the left hand while pouring evenly into the three cups."
    required_arm_ids = ("left", "right")
    config_fields = ContinuousTask.config_fields | {
        "flow_ml_s",
        "steep_tau_s",
        "max_strength",
        "max_strength_spread",
        "volume_spread_ml",
        "spill_tolerance_ml",
        "residue_ml",
        "tea_group_jitter_xy_m",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        jitter = self.config.get("tea_group_jitter_xy_m")
        if jitter is None:
            return
        dx, dy = sample_xy_jitter(self.rng, jitter)
        group_ids = {"tray", "pot", "lid", "pot_rest", *CUPS}
        updated = []
        for entity in self.definitions:
            if entity.entity_id in group_ids:
                pos = (
                    float(entity.position[0]) + dx,
                    float(entity.position[1]) + dy,
                    float(entity.position[2]),
                )
                entity = replace(entity, position=pos)
                self.origins[entity.entity_id] = pos
            updated.append(entity)
        self.definitions = tuple(updated)
        self.sampled["tea_group_offset_xy_m"] = [round(dx, 5), round(dy, 5)]

    def reset_state(self):
        self.remaining = CAPACITY
        self.volumes = [0.0] * 3
        self.qualified_volumes = [0.0] * len(CUPS)
        self.solute = [0.0] * 3
        self.spilled = self.peak_tilt = self.qualified_ml = 0.0
        self.failure = ""
        self.visits = []
        self.qualified_visits = []
        self.next_visual = 0.0
        self._lid_displaced_s = 0.0
        self._last_cup_heights = [None, None, None]
        self._last_stream_active = None
        cfg = self.config
        self._flow_ml_s = float(cfg.flow_ml_s)
        self._steep_tau_s = float(cfg.steep_tau_s)
        self._max_strength = float(cfg.max_strength)
        self._max_strength_spread = float(cfg.max_strength_spread)
        self._volume_spread_ml = max(float(cfg.volume_spread_ml), 10.0)
        self._spill_tolerance_ml = max(float(cfg.spill_tolerance_ml), 8.0)
        self._residue_ml = max(float(cfg.residue_ml), 10.0)

    def update(self, state, dt):
        objs = state["entities"]
        pot, lid = objs["pot"], objs["lid"]
        vessel = pose(pot)
        rot = pot["rotation"]
        angle = degrees(acos(max(-1.0, min(1.0, rot[2][2]))))
        if angle > self.peak_tilt:
            self.peak_tilt = angle
        seat = pose(lid).relative_to(vessel)
        lid_tilt_sq = seat.orientation_wxyz[1] ** 2 + seat.orientation_wxyz[2] ** 2
        if (
            xy_distance(seat.position_m, (0.0, 0.0)) > 0.030
            or abs(seat.position_m[2] - LID_SEAT[2]) > 0.030
            or lid_tilt_sq > sin(radians(35.0) / 2.0) ** 2
        ):
            self._lid_displaced_s += dt
            if self._lid_displaced_s >= 0.5:
                self.failure = self.failure or "lid_displaced"
        else:
            self._lid_displaced_s = 0.0
        capacity = cylindrical_retained_capacity_ml(rot, radius=POT_RADIUS, height=POT_DEPTH)
        amount = min(self._flow_ml_s * dt, max(0.0, self.remaining - capacity))
        self.remaining -= amount
        now = state["sim_time_s"]
        strength = 1 - exp(-now / self._steep_tau_s)
        outlet = None
        cup = None
        captured = 0.0
        if amount > 0.0:
            outlet = vessel.apply(SPOUT)
            cup = next(
                (
                    i
                    for i, name in enumerate(CUPS)
                    if ray_enters_cylinder(
                        outlet,
                        objs[name]["position"],
                        objs[name]["rotation"],
                        radius=CUP_RADIUS,
                        rim=CUP_RIM,
                    )
                ),
                None,
            )
            if cup is not None:
                captured = min(
                    amount,
                    max(0.0, pi * CUP_RADIUS**2 * (CUP_RIM - 0.005) * 1e6 - self.volumes[cup]),
                )
                self.volumes[cup] += captured
                self.solute[cup] += captured * strength
                if captured > 1e-6 and (not self.visits or self.visits[-1] != cup):
                    self.visits.append(cup)
                if captured > 0 and service_grip(state):
                    self.qualified_ml += captured
                    self.qualified_volumes[cup] += captured
                    if captured > 1e-6 and (
                        not self.qualified_visits or self.qualified_visits[-1] != cup
                    ):
                        self.qualified_visits.append(cup)
            self.spilled += amount - captured
        for i, name in enumerate(CUPS):
            if self.volumes[i] <= 0.0:
                continue
            held = cylindrical_retained_capacity_ml(
                objs[name]["rotation"], radius=CUP_RADIUS, height=CUP_RIM - 0.005
            )
            if held < self.volumes[i]:
                self.spilled += self.volumes[i] - held
                self.solute[i] *= held / self.volumes[i]
                self.qualified_volumes[i] *= held / self.volumes[i]
                self.volumes[i] = held
        if self.spilled > self._spill_tolerance_ml:
            self.failure = self.failure or "tea_spilled"
        if now < self.next_visual:
            return ()
        self.next_visual = now + 0.05
        commands = []
        inv_cup_area = 1e-6 / (pi * CUP_RADIUS**2)
        for i, (name, volume) in enumerate(zip(CUPS, self.volumes)):
            height = volume * inv_cup_area
            q_h = round(height, 5)
            if self._last_cup_heights[i] != q_h:
                self._last_cup_heights[i] = q_h
                commands.append(
                    VisualCommand(
                        name,
                        "Liquid",
                        translation=(0, 0, 0.005 + height / 2),
                        scale=(1, 1, max(0.0001, height / 0.002)),
                    )
                )
        if amount > 1e-6:
            if outlet is None:
                outlet = vessel.apply(SPOUT)
            length = max(
                0.0,
                outlet[2] - (objs[CUPS[cup]]["position"][2] + CUP_RIM if cup is not None else 0.80),
            )
        else:
            length = 0.0
        if amount > 1e-6 and length > 0.002:
            inv_v = vessel.inverse()
            w, x, y, z = inv_v.orientation_wxyz
            # World-down cylinder expressed in the moving pot's frame.
            center = inv_v.apply((outlet[0], outlet[1], outlet[2] - length / 2))
            commands.append(
                VisualCommand(
                    "pot",
                    "Stream",
                    translation=center,
                    orientation_wxyz=(w, x, y, z),
                    scale=(1, 1, length / 0.002),
                )
            )
            self._last_stream_active = True
        elif self._last_stream_active is not False:
            commands.append(VisualCommand("pot", "Stream", scale=(0.0001,) * 3))
            self._last_stream_active = False
        return tuple(commands)

    def state_fields(self):
        return {
            "tea": {
                "cup_ml": list(self.volumes),
                "remaining_ml": self.remaining,
                "spill_ml": self.spilled,
                "visits": list(self.visits),
            }
        }

    def subtask_progress(self, state, result):
        target_total = 0.80 * CAPACITY
        return {
            "qualified_pour": (35, fraction(sum(self.volumes), target_total)),
            "qualified_cups_filled": (35, fraction(min(self.volumes), 32.0)),
            "qualified_repeat_pours": (20, fraction(self.qualified_ml, target_total)),
        }

    @measured_progress
    def evaluate(self, state):
        strength = [s / v if v else 0.0 for s, v in zip(self.solute, self.volumes)]
        metrics = dict(zip((f"{cup}_ml" for cup in CUPS), self.volumes))
        for i, cup in enumerate(CUPS):
            metrics[cup + "_strength"] = strength[i]
            metrics[cup + "_visits"] = self.visits.count(i)
        metrics.update(
            remaining_ml=self.remaining,
            spill_ml=self.spilled,
            peak_tilt_deg=self.peak_tilt,
            strength_spread=max(strength) - min(strength),
            qualified_ml=self.qualified_ml,
        )
        if self.failure:
            return TaskResult(TaskStatus.FAILURE, self.failure, metrics)
        ready = (
            self.remaining <= self._residue_ml
            and max(self.volumes) - min(self.volumes) <= self._volume_spread_ml
            and self.qualified_ml >= 0.80 * CAPACITY
        )
        return self.held_success(state, ready, "three_cups_evenly_drained", metrics)
