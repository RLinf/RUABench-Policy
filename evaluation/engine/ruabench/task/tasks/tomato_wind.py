"""Drive the tomato's physical bodies with the Rondo desk fan's bounded air jet."""

from math import cos, isfinite, pi, sin, tanh
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.env.scene.scene_types import BodyWrenchCommand, VisualCommand
from ruabench.task.shared.task_families.wind_shield.jet import local_air_velocity

# Equivalent projected areas for the fan-exposed parts of each fruiting lateral.
# The effective area loads the branch; direct fruit drag uses its own diameter.
CANOPY_DRAG_AREA_M2 = 0.022
# 100 mm of branch, 3.2 mm mean diameter, cylinder drag coefficient 1.1.
BARE_TRUSS_DRAG_AREA_M2 = 0.10 * 0.0032 * 1.1
FRUIT_DRAG_AREA_M2 = 0.47 * pi * 0.018**2
LEAF_AREA_M2 = 0.00065
LEAF_COM_M = np.array([0.0249601, -0.000934032, 0.000088991])
LEAF_PRESSURE_CENTER_M = np.array([0.042, 0.0, 0.0])
SLOW_GUST_GAIN = 0.15


class TomatoBreeze:
    # WIND-SHIELD-01 provides the core jet profile, outlet geometry and rotor
    # protocol. Add time variation here without changing the source task.
    local_air_velocity = local_air_velocity

    def __init__(self, field, fan, start_s, rng):
        self.config = SimpleNamespace(wind_field=field)
        parameters = fan.parameters
        outlet = parameters["wind_outlet"]
        axes = Rotation.from_quat(
            np.roll(parameters.get("initial_orientation_wxyz", (1.0, 0.0, 0.0, 0.0)), -1)
        )
        self.outlet = np.asarray(fan.position) + axes.apply(outlet["position_m"])
        direction = axes.apply(outlet["direction"])
        self.jet_direction = direction / np.linalg.norm(direction)
        self.outlet_radius = outlet["radius_m"]
        self.rotor = parameters["fan_rotor"]
        self.start_s = start_s
        self.phase = rng.uniform(0.0, 2 * pi)
        self.gust_hz = rng.uniform(0.67, 0.92)
        self.drift_hz = rng.uniform(0.20, 0.31)
        self.dynamic_pressure = 0.5 * field.air_density_kg_m3
        self.gust_gain = getattr(field, "gust_gain", 0.52)
        if not isfinite(self.gust_gain) or not 0 <= self.gust_gain <= 1 - SLOW_GUST_GAIN:
            raise ValueError("wind_field.gust_gain must keep the airflow nonnegative")
        self.leaf_area_m2 = getattr(field, "leaf_area_m2", LEAF_AREA_M2)
        if not isfinite(self.leaf_area_m2) or self.leaf_area_m2 <= 0:
            raise ValueError("wind_field.leaf_area_m2 must be finite and positive")
        self.truss_load_limit_n = getattr(field, "truss_load_limit_n", None)
        limit = self.truss_load_limit_n
        if limit is not None and (not isfinite(limit) or limit <= 0):
            raise ValueError("wind_field.truss_load_limit_n must be finite and positive")

    def sample(self, sim_time_s):
        """Evaluate the smooth fan ramp, jet gust and small planar meander at a physics tick."""
        elapsed = max(0.0, sim_time_s - self.start_s)
        progressive = min(1.0, elapsed / 0.65)
        ramp = progressive**2 * (3.0 - 2.0 * progressive)
        fast = 2 * pi * self.gust_hz * elapsed + self.phase
        slow = 2 * pi * self.drift_hz * elapsed - 0.7 * self.phase
        scale = ramp * (1.0 + self.gust_gain * sin(fast) + SLOW_GUST_GAIN * sin(slow))
        angle = 0.060 * sin(slow) + 0.035 * sin(fast + 0.6)
        return elapsed, scale, cos(angle), sin(angle)

    def velocity(self, position, sample):
        _, scale, yaw_cos, yaw_sin = sample
        if not scale or not self.config.wind_field.speed_m_s:
            return np.zeros(3)
        ax, ay, az = self.local_air_velocity(position)
        return scale * np.array([yaw_cos * ax - yaw_sin * ay, yaw_sin * ax + yaw_cos * ay, az])

    def drag(self, air, velocity, drag_area_m2):
        # Drag is applied only within the fan jet. A speed of zero reproduces
        # the still-air physics rather than adding another damping term.
        if not air.any():
            return np.zeros(3)
        relative = air - velocity
        return self.dynamic_pressure * drag_area_m2 * np.linalg.norm(relative) * relative

    def rotor_command(self, sample):
        speed = self.rotor["speed_rad_s"] if self.config.wind_field.speed_m_s else 0.0
        half_angle = 0.5 * sample[0] * speed
        return VisualCommand(
            "fan",
            self.rotor["part_id"],
            orientation_wxyz=(
                cos(half_angle),
                *(value * sin(half_angle) for value in self.rotor["axis"]),
            ),
        )

    def leaf_load(self, name, leaf, sample):
        rotation = np.asarray(leaf["rotation"])
        center = rotation @ LEAF_PRESSURE_CENTER_M
        arm = center - rotation @ LEAF_COM_M
        air = self.velocity(leaf["position"] + center, sample)
        surface_velocity = np.asarray(leaf["velocity"]) + np.cross(leaf["angular_velocity"], arm)
        speed = np.linalg.norm(air)
        incidence = abs(air @ rotation[:, 2]) / speed if speed else 0.0
        force = self.drag(air, surface_velocity, self.leaf_area_m2 * (0.34 + 0.66 * incidence))
        return BodyWrenchCommand(name, tuple(force), tuple(np.cross(arm, force))), float(speed)

    def fruit_load(self, name, fruit, sample):
        air = self.velocity(fruit["position"], sample)
        force = self.drag(air, fruit["velocity"], FRUIT_DRAG_AREA_M2)
        return BodyWrenchCommand(name, tuple(force)), float(np.linalg.norm(air))

    def truss_load(self, stem, sample, *, attached):
        air = self.velocity(stem["position"], sample)
        # The attached fruiting assembly transmits the effective canopy load.
        # The severed branch-side remnant uses its exposed cylinder area;
        # independent leaves and the released fruit keep their own drag.
        area = CANOPY_DRAG_AREA_M2 if attached else BARE_TRUSS_DRAG_AREA_M2
        force = self.drag(air, stem["velocity"], area)
        # A bending lateral sheds load as its projected foliage turns into
        # the flow. Saturate the equivalent canopy load smoothly.
        if attached and self.truss_load_limit_n is not None:
            load = np.linalg.norm(force)
            if load:
                force *= self.truss_load_limit_n * tanh(load / self.truss_load_limit_n) / load
        return force
