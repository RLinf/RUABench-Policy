"""Leafless constant-speed conveyor tomato harvesting task for Dual-ARX5 (isolated variant)."""

from dataclasses import replace
from math import dist, hypot, sqrt

import numpy as np

from ruabench.core.config import as_vec3
from ruabench.core.state import contact_forces_by_arm
from ruabench.env.scene.scene_types import (
    BodyWrenchCommand,
    PartCollisionCommand,
    RaySpec,
    ReleaseConnectionCommand,
    VisualCommand,
)
from ruabench.experts.tasks.tomato_conveyor import TomatoConveyorSequence
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.domain.basket_recovery import BasketRecoveryBase
from ruabench.task.shared.domain.tomato_canopy import (
    truss_extension_m,
    truss_geometry,
    truss_layout,
)
from ruabench.task.shared.domain.tomato_damage import GripDamage, indent_visual, restore_visual
from ruabench.task.shared.domain.tomato_shears import Scissors, precompute_blade_xforms, working_point
from ruabench.task.shared.domain.tomato_stem import (
    attached_inverse_mass,
    attached_wrench,
    remnant_wrench,
    truss_mass_properties,
)
from ruabench.task.shared.subtask_score import measured_progress


def _quat_inv_rot_entries(q_wxyz):
    """Row-major entries of R(q)^T for a wxyz quaternion (matches Rotation.inv().apply)."""
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    n2 = w * w + x * x + y * y + z * z
    if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
        inv = 1.0 / sqrt(n2)
        w *= inv
        x *= inv
        y *= inv
        z *= inv
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy + wz),
        2.0 * (xz - wy),
        2.0 * (xy - wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz + wx),
        2.0 * (xz + wy),
        2.0 * (yz - wx),
        1.0 - 2.0 * (xx + yy),
    )


class TomatoConveyorBareTask(ContinuousTask):
    """Leafless tomato plant transported on a constant-speed conveyor through the Dual-ARX5 workcell.

    No leaves, no fan, no wind, and no conveyor deceleration/stopping. A tabletop
    conveyor glides the bare potted tomato plant at constant velocity along -Y through
    the dual-arm workspace; the left ARX5 tracks and gently grasps the moving ripe red
    tomato (< 3 N), the right ARX5 harvest shears track and cleanly sever its pedicel
    on the fly, the right arm withdraws clear of the moving plant, and the left arm
    delivers the undamaged tomato into the tabletop basket while the plant keeps rolling.
    """

    task_id = "B-TOMATO-CONVEYOR-01"
    expert_sequence = TomatoConveyorSequence

    config_fields = ContinuousTask.config_fields | {
        "conveyor_start_y_m",
        "conveyor_speed_m_s",
        "shears_withdraw_clearance_m",
    }

    instruction = (
        "Track the leafless tomato plant moving along the constant-speed conveyor. "
        "Gently grasp and hold the moving ripe red tomato with the left gripper without "
        "bruising it, sever its pedicel stem cleanly on the fly with the right harvest "
        "shears, withdraw the shears clear of the plant, and place the undamaged tomato "
        "into the tabletop basket."
    )

    @staticmethod
    def validate_expert_recipe(recipe, entities):
        if set(recipe) - {"strategy"} or recipe.get("strategy") != "conveyor_bare_harvest":
            raise ValueError("tomato conveyor expert requires the conveyor_bare_harvest strategy")
        return recipe

    def build_scene(self, builder):
        super().build_scene(builder)
        builder.add_ray(
            RaySpec(
                "downward_at_pedicel", (0.0, 0.0, 0.030), distance_m=0.014, origin_entity="tomato0"
            )
        )

    @property
    def conveyor_start_y_m(self):
        return float(self.config.get("conveyor_start_y_m", 0.34))

    @property
    def conveyor_speed_m_s(self):
        return float(self.config.get("conveyor_speed_m_s", 0.036))

    @property
    def shears_withdraw_clearance_m(self):
        return float(self.config.get("shears_withdraw_clearance_m", 0.075))

    def conveyor_profile(self, time_s):
        """Pure constant-velocity conveyor motion along -Y (zero deceleration, never stops)."""
        speed = self.conveyor_speed_m_s
        dy = self.conveyor_start_y_m - speed * float(time_s)
        return dy, -speed, 0.0

    def sample_episode(self, seed):
        super().sample_episode(seed)
        order = [0, 1, 2]
        if seed:
            self.rng.shuffle(order)

        # Config positions for tomato*/stem*/planter/shoot are authored at dy = 0 reference.
        base_origins = {e.entity_id: tuple(e.position) for e in self.definitions}
        stem_assets = {
            e.entity_id: e.parameters["usd_path"]
            for e in self.definitions
            if e.entity_id.startswith("stem")
        }
        start_y = self.conveyor_start_y_m

        stop_origins = {}
        rows = []
        for entity in self.definitions:
            name = entity.entity_id
            if name.startswith(("tomato", "stem")):
                placed = name[:-1] + str(order[int(name[-1])])
                stop_pos = base_origins[placed]
                stop_origins[name] = stop_pos
                spawn_pos = (stop_pos[0], stop_pos[1] + start_y, stop_pos[2])
                params = entity.parameters
                if name.startswith("stem"):
                    params = {**params, "usd_path": stem_assets[placed]}
                entity = replace(entity, position=spawn_pos, parameters=params)
            else:
                stop_origins[name] = base_origins[name]
                if name == "shoot":
                    moving = [
                        f"Body/{kind}{slot}_{index}"
                        for slot, branch in enumerate(truss_layout())
                        for index, side in enumerate(branch.get("sides", ()))
                        for kind in (
                            ("TrussSide", "GreenFruit", "GreenCalyx")
                            if "fruit_offset_m" in side
                            else ("TrussSide",)
                        )
                    ]
                    existing = {p["name"] for p in entity.parameters.get("parts", ())}
                    extra_parts = [
                        {"name": part, "collision": False}
                        for part in moving
                        if part not in existing
                    ]
                    params = {
                        **entity.parameters,
                        "parts": [*entity.parameters.get("parts", ()), *extra_parts],
                    }
                    entity = replace(entity, parameters=params)
            rows.append(entity)

        self.definitions = tuple(rows)
        self.origins = {e.entity_id: e.position for e in rows}
        self.stop_origins = stop_origins
        self._stop_origins_np = {k: np.asarray(v, dtype=float) for k, v in stop_origins.items()}
        self._stop_origins_stem = tuple(
            as_vec3(stop_origins[f"stem{i}"], f"stem{i} reference origin") for i in range(3)
        )
        self.shoot_origin = self._stop_origins_np["shoot"]
        self._shoot_origin_xyz = (
            float(self.shoot_origin[0]),
            float(self.shoot_origin[1]),
            float(self.shoot_origin[2]),
        )
        self.basket = next(e for e in rows if e.entity_id == "basket")
        self.sampled["slot_permutation"] = order
        self.sampled["conveyor_start_y_m"] = start_y
        self.sampled["conveyor_speed_m_s"] = self.conveyor_speed_m_s
        self.truss_dynamics = [truss_mass_properties(truss_layout()[slot]) for slot in order]
        self.loaded_inverse_masses = [
            attached_inverse_mass(*properties) for properties in self.truss_dynamics
        ]

    def reset_state(self):
        self.damage = [GripDamage(threshold_n=8.0, duration_s=0.30) for _ in range(3)]
        self.shears = [Scissors() for _ in range(3)]
        self.outward = None
        self.grasp_dwell = [0.0] * 3
        self.capture = [None] * 3
        self.contact_loss = [0.0] * 3
        self.cut_position = None
        self.detached = set()
        self.cut = set()
        self.grasped_ripe = False
        self.confirmed_hold_cut = False
        self.carried = False
        self.failure = ""
        self.process = {}
        self._substep_sim_time_s = 0.0
        self._substep_attached = [True, True, True]

    def reset(self, context, rng):
        super().reset(context, rng)
        context.reset_connections()
        self.fruit_paths = [context.entity_prim_paths[f"tomato{i}"] for i in range(3)]
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        self.reset_rims = []
        for i, path in enumerate(self.fruit_paths):
            prim = stage.GetPrimAtPath(path)
            restore_visual(prim)
            if not prim.GetChild("CutRim").GetAttribute("physics:collisionEnabled").Get():
                self.reset_rims.append(PartCollisionCommand(f"tomato{i}", "CutRim", True))

    _basket_bounds = BasketRecoveryBase.basket_bounds
    contains = BasketRecoveryBase.contains

    @staticmethod
    def fruit_stem_surface(name, *, cut):
        length = 0.0046 if cut else 0.005
        return VisualCommand(
            name,
            "FruitStemSurface",
            scale=(1.0, 1.0, length / 0.005),
            translation=(0.0, 0.0, 0.018 + length / 2),
        )

    def visual_commands_at_capture(self, state):
        sim_time = state["sim_time_s"]
        dy, _, _ = self.conveyor_profile(sim_time)
        live_shoot_origin = self.shoot_origin + np.array([0.0, dy, 0.0])
        # All twigs/side-stalk/green-berry live under /Model/Body, so Body translates smoothly
        # along the conveyor while twigs bend purely in Body-local coordinates (zero drift!).
        twigs = tuple(
            VisualCommand(
                "shoot",
                f"Body/{name}",
                mesh_points=points,
                translation=pose[0] if pose else None,
                orientation_wxyz=pose[1] if pose else None,
            )
            for name, points, pose in truss_geometry(
                state["entities"],
                live_shoot_origin,
                self.sampled["slot_permutation"],
                truss_layout(),
            )
        )
        return (
            VisualCommand("planter", "Body", translation=(0.0, dy, 0.0)),
            VisualCommand("shoot", "Body", translation=(0.0, dy, 0.0)),
            *twigs,
        )

    def visual_commands_at_reset(self, state):
        return (
            *self.reset_rims,
            *self.visual_commands_at_capture(state),
            *(self.fruit_stem_surface(f"tomato{i}", cut=False) for i in range(3)),
        )

    def _compute_outward_vectors(self):
        vectors = []
        for i in range(3):
            delta = np.asarray(self.stop_origins[f"stem{i}"]) - self.shoot_origin
            radial = np.array([delta[0], delta[1], 0.0], dtype=float)
            norm = float(np.linalg.norm(radial))
            vectors.append(radial / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0]))
        return vectors

    def update(self, state, dt):
        entities, arms = state["entities"], state["robots"]
        sim_time = state["sim_time_s"]
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        wrench_dt = dt / substeps if substeps > 1 else dt
        dy, vy, _ = self.conveyor_profile(sim_time)
        so_xyz = getattr(self, "_shoot_origin_xyz", None)
        if so_xyz is None:
            so_xyz = (
                float(self.shoot_origin[0]),
                float(self.shoot_origin[1]),
                float(self.shoot_origin[2]),
            )
            self._shoot_origin_xyz = so_xyz
        live_shoot_origin = (so_xyz[0], so_xyz[1] + dy, so_xyz[2])
        # Visual updates run at camera capture rate via visual_commands_at_capture(state);
        # avoid redundant 200 Hz USD mesh point writes during physics stepping.
        commands = []

        if self.outward is None:
            self.outward = self._compute_outward_vectors()

        stop_stems = getattr(self, "_stop_origins_stem", None)
        if stop_stems is None:
            stop_stems = tuple(
                (
                    float(self.stop_origins[f"stem{i}"][0]),
                    float(self.stop_origins[f"stem{i}"][1]),
                    float(self.stop_origins[f"stem{i}"][2]),
                )
                for i in range(3)
            )
            self._stop_origins_stem = stop_stems

        left_arm = arms["left"]
        w00, w01, w02, w10, w11, w12, w20, w21, w22 = _quat_inv_rot_entries(
            left_arm["hand_quaternion"]
        )
        lh_pos = left_arm["hand_position"]
        lhx, lhy, lhz = float(lh_pos[0]), float(lh_pos[1]), float(lh_pos[2])

        shears = arms["right"]["shears"]
        blades = precompute_blade_xforms(shears)
        rest_twist = (0.0, float(vy), 0.0, 0.0, 0.0, 0.0)
        slot_perm = self.sampled["slot_permutation"]
        self.process["conveyor_dy_m"] = float(dy)
        self.process["conveyor_vy_m_s"] = float(vy)

        for i in range(3):
            name, stem_name = f"tomato{i}", f"stem{i}"
            fruit, stem = entities[name], entities[stem_name]
            outward = self.outward[i]
            ox, oy, oz = float(outward[0]), float(outward[1]), float(outward[2])
            slot = slot_perm[i]

            left = contact_forces_by_arm(fruit)["left"]
            fingers = (left["left_finger_n"], left["right_finger_n"])
            was_damaged = self.damage[i].damaged
            self.damage[i].update(fingers, dt)
            if self.damage[i].damaged and not was_damaged:
                import omni.usd

                stage = omni.usd.get_context().get_stage()
                prim = stage.GetPrimAtPath(self.fruit_paths[i])
                indent_visual(prim, left_arm, fruit["orientation_wxyz"])
                points = prim.GetChild("Skin").GetChild("fruit").GetAttribute("points").Get()
                commands.append(VisualCommand(name, "Skin/fruit", mesh_points=np.array(points)))

            attached = fruit["connections"]["pedicel"]
            peak_left = (
                (fruit.get("contact_force_peak_by_arm_n") or {}).get("left")
                if substeps > 1
                else None
            )
            grasp_fingers = (
                (
                    max(fingers[0], peak_left["left_finger_n"]),
                    max(fingers[1], peak_left["right_finger_n"]),
                )
                if peak_left is not None
                else fingers
            )
            engaged = min(grasp_fingers) > (0.075 if attached else 0.035)
            self.contact_loss[i] = 0.0 if engaged else self.contact_loss[i] + dt
            fpos = fruit["position"]
            fx_d = float(fpos[0]) - lhx
            fy_d = float(fpos[1]) - lhy
            fz_d = float(fpos[2]) - lhz
            relative = (
                w00 * fx_d + w01 * fy_d + w02 * fz_d,
                w10 * fx_d + w11 * fy_d + w12 * fz_d,
                w20 * fx_d + w21 * fy_d + w22 * fz_d,
            )
            loss_limit_s = 0.25 if attached else 0.60
            if self.contact_loss[i] > loss_limit_s:
                self.capture[i] = None
                self.grasp_dwell[i] = 0.0
            if engaged:
                if self.capture[i] is None:
                    self.capture[i] = (
                        relative,
                        ox * float(fpos[0]) + oy * float(fpos[1]) + oz * float(fpos[2]),
                    )
                self.grasp_dwell[i] += dt
                if i == 0 and self.grasp_dwell[0] >= 0.08:
                    self.grasped_ripe = True
            slip = dist(relative, self.capture[i][0]) if self.capture[i] is not None else 0.0
            if attached and slip > 0.030:
                self.capture[i] = None
                self.grasp_dwell[i] = 0.0

            pos = stem["position"]
            rcx, rcy, rcz = stop_stems[i]
            rest_cut = (rcx, rcy + dy, rcz)
            dx = float(pos[0]) - rest_cut[0]
            dy_d = float(pos[1]) - rest_cut[1]
            dz = float(pos[2]) - rest_cut[2]
            pull = ox * dx + oy * dy_d + oz * dz
            stem_mass, stem_inertia = self.truss_dynamics[i]

            axial_load = 0.0
            if attached:
                spring, torque = attached_wrench(
                    stem,
                    rest_cut,
                    outward,
                    wrench_dt,
                    stem_mass,
                    self.loaded_inverse_masses[i],
                    rest_twist=rest_twist,
                )
                srot = stem["rotation"]
                axial_load = (
                    float(srot[0][2]) * spring[0]
                    + float(srot[1][2]) * spring[1]
                    + float(srot[2][2]) * spring[2]
                )
                self.process[f"attached_axial_force_{name}_n"] = axial_load

            extension = truss_extension_m(slot, live_shoot_origin, stem)
            if (
                attached
                and i not in self.detached
                and (extension > 0.120 or hypot(dx, dy_d, dz) > 0.220)
            ):
                commands.append(ReleaseConnectionCommand(name, "pedicel"))
                self.detached.add(i)
                self.failure = "shoot_overstretched"

            load = contact_forces_by_arm(stem)["right"]
            peak_right = (
                (stem.get("contact_force_peak_by_arm_n") or {}).get("right")
                if substeps > 1
                else None
            )
            blade_loads = (
                (
                    max(load["left_finger_n"], peak_right["left_finger_n"]),
                    max(load["right_finger_n"], peak_right["right_finger_n"]),
                )
                if peak_right is not None
                else (load["left_finger_n"], load["right_finger_n"])
            )
            cut_data = self.shears[i].sample(
                shears, pos, blade_loads_n=blade_loads, dt=dt, _blades=blades
            )
            if cut_data["cut"]:
                self.process[f"aligned_closure_{name}"] = True

            measured_grasp = engaged and (
                (self.capture[i] is not None and self.grasp_dwell[i] >= 0.05)
                or (i == 0 and self.grasped_ripe)
            )
            if attached and i not in self.detached and cut_data["cut"]:
                commands.append(PartCollisionCommand(name, "CutRim", False))
                commands.append(self.fruit_stem_surface(name, cut=True))
                commands.append(ReleaseConnectionCommand(name, "pedicel"))
                self.detached.add(i)
                self.cut.add(i)
                self.process.update(
                    {
                        f"cut_time_{name}_s": sim_time,
                        f"cut_conveyor_dy_{name}_m": float(dy),
                        f"cut_left_finger_{name}_n": fingers[0],
                        f"cut_right_finger_{name}_n": fingers[1],
                        f"cut_grasp_dwell_{name}_s": self.grasp_dwell[i],
                        f"cut_blade_angle_{name}_rad": cut_data["blade_angle_rad"],
                        f"cut_left_blade_{name}_n": blade_loads[0],
                        f"cut_right_blade_{name}_n": blade_loads[1],
                        f"cut_blade_pressure_{name}_s": cut_data["pressure_time_s"],
                        f"cut_slip_{name}_m": slip,
                        f"cut_plane_error_{name}_m": cut_data["plane_error_m"],
                    }
                )
                if i:
                    self.failure = "unripe_fruit_cut"
                else:
                    self.confirmed_hold_cut = measured_grasp
                    self.cut_position = tuple(fpos)
                    if not measured_grasp:
                        self.failure = "cut_without_grasp"

            if not attached or i in self.detached:
                spring, torque = remnant_wrench(
                    stem,
                    rest_cut,
                    wrench_dt,
                    stem_mass,
                    stem_inertia,
                    rest_twist=rest_twist,
                )

            commands.append(BodyWrenchCommand(stem_name, force_n=spring, torque_nm=torque))

            if i == 0 and not attached and self.confirmed_hold_cut:
                if fpos[2] < 0.72 and not self.contains(state, "tomato0"):
                    self.failure = "fruit_lost_in_transfer"
                if dist(fpos, self.cut_position) > 0.030:
                    self.carried = True

            self.process.update(
                {
                    f"cut_{name}": i in self.cut,
                    f"attached_{name}": attached,
                    f"slip_{name}_m": slip,
                    f"pull_{name}_m": pull,
                    f"truss_extension_{name}_m": extension,
                    f"grasp_dwell_{name}_s": self.grasp_dwell[i],
                    f"grip_peak_{name}_n": self.damage[i].peak_n,
                    f"damage_{name}": self.damage[i].damaged,
                    f"overload_{name}_s": self.damage[i].dwell_s,
                    f"scissors_{name}": cut_data,
                }
            )

        self._substep_sim_time_s = float(sim_time)
        self._substep_attached = [
            bool(entities[f"tomato{i}"]["connections"]["pedicel"]) and i not in self.detached
            for i in range(3)
        ]
        self.process.update(held_at_cut=self.confirmed_hold_cut, carried_after_cut=self.carried)
        return tuple(commands)

    def step_substep_forces(self, scene, dt):
        """Recompute critically-damped pedicel/remnant spring wrenches at 200Hz."""
        if self.outward is None:
            self.outward = self._compute_outward_vectors()
        stop_stems = getattr(self, "_stop_origins_stem", None)
        if stop_stems is None:
            stop_stems = tuple(
                (
                    float(self.stop_origins[f"stem{i}"][0]),
                    float(self.stop_origins[f"stem{i}"][1]),
                    float(self.stop_origins[f"stem{i}"][2]),
                )
                for i in range(3)
            )
            self._stop_origins_stem = stop_stems
        sim_time = getattr(self, "_substep_sim_time_s", 0.0)
        dy, vy, _ = self.conveyor_profile(sim_time)
        rest_twist = (0.0, float(vy), 0.0, 0.0, 0.0, 0.0)
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        attached_flags = getattr(self, "_substep_attached", (True, True, True))
        for i in range(3):
            stem_obj = scene.get(f"stem{i}")
            wpos, quat, rot, lin, ang = stem_obj.read_substep_kinematics(dt)
            stem = {
                "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                "orientation_wxyz": quat,
                "rotation": rot,
                "velocity": lin,
                "angular_velocity": ang,
            }
            rcx, rcy, rcz = stop_stems[i]
            rest_cut = (rcx, rcy + dy, rcz)
            stem_mass, stem_inertia = self.truss_dynamics[i]
            if attached_flags[i] and i not in self.detached:
                spring, torque = attached_wrench(
                    stem,
                    rest_cut,
                    self.outward[i],
                    dt,
                    stem_mass,
                    self.loaded_inverse_masses[i],
                    rest_twist=rest_twist,
                )
            else:
                spring, torque = remnant_wrench(
                    stem,
                    rest_cut,
                    dt,
                    stem_mass,
                    stem_inertia,
                    rest_twist=rest_twist,
                )
            stem_obj.apply_wrench(spring, torque)
        self._substep_sim_time_s = sim_time + dt

    def _shears_withdrawn(self, state):
        if self.cut_position is None:
            return False
        shears = state["robots"]["right"]["shears"]
        tip = working_point(shears)
        entities = state["entities"]
        clear_m = min(self.shears_withdraw_clearance_m, 0.045)
        d_cut = float(np.linalg.norm(tip - np.asarray(self.cut_position)))
        d_stem = float(np.linalg.norm(tip - np.asarray(entities["stem0"]["position"])))
        d_fruit = float(np.linalg.norm(tip - np.asarray(entities["tomato0"]["position"])))
        max_shear_contact = 0.0
        for i in range(3):
            for key in (f"stem{i}", f"tomato{i}"):
                right_c = contact_forces_by_arm(entities[key])["right"]
                max_shear_contact = max(
                    max_shear_contact, right_c["left_finger_n"], right_c["right_finger_n"]
                )
        self.process["shears_clear_cut_m"] = d_cut
        self.process["shears_clear_stem_m"] = d_stem
        self.process["shears_max_contact_n"] = max_shear_contact
        return (
            d_cut >= clear_m
            and d_stem >= clear_m
            and d_fruit >= clear_m
            and max_shear_contact < 0.05
        )

    def subtask_progress(self, state, result):
        in_basket = bool(result.metrics.get("fruit_stable_in_basket", 0))
        return {
            "ripe_fruit_grasped": (15, self.grasped_ripe),
            "ripe_fruit_cut": (
                25,
                0 in self.cut
                and self.confirmed_hold_cut
                and not result.metrics.get("attached_tomato0", 1),
            ),
            "shears_withdrawn": (10, result.metrics.get("shears_withdrawn_live", 0)),
            "fruit_carried": (15, self.carried),
            "fruit_released_in_basket": (15, in_basket),
            "fruit_undamaged": (10, in_basket and not self.damage[0].damaged),
        }

    @measured_progress
    def evaluate(self, state):
        metrics = {
            k: float(v) for k, v in self.process.items() if isinstance(v, (bool, int, float))
        }
        for i in range(3):
            metrics[f"attached_tomato{i}"] = float(
                state["entities"][f"tomato{i}"]["connections"]["pedicel"]
            )
            for key, value in self.process.get(f"scissors_tomato{i}", {}).items():
                if isinstance(value, (bool, int, float)):
                    metrics[f"tomato{i}_{key}"] = float(value)
        shears_clear = (0 in self.cut) and self._shears_withdrawn(state)
        metrics["shears_withdrawn_live"] = float(shears_clear)
        if self.failure:
            return TaskResult(TaskStatus.FAILURE, self.failure, metrics)
        if not all(metrics[f"attached_tomato{i}"] for i in (1, 2)):
            return TaskResult(TaskStatus.FAILURE, "unripe_fruit_detached", metrics)
        fruit = state["entities"]["tomato0"]
        contained = self.contains(state, "tomato0")
        contacts = contact_forces_by_arm(fruit)
        released = max(force for hand in contacts.values() for force in hand.values()) < 0.05
        supported = fruit["support_contact_n"].get("basket", 0.0) > 0.03
        ready = (
            self.detached == {0}
            and self.confirmed_hold_cut
            and not fruit["connections"]["pedicel"]
            and self.carried
            and contained
            and supported
            and released
            and hypot(*fruit["velocity"]) < 0.035
        )
        withdrawn = ready and shears_clear
        undamaged_complete = withdrawn and not self.damage[0].damaged
        metrics["fruit_stable_in_basket"] = float(ready)
        metrics["shears_clear_at_placement"] = float(withdrawn)
        return self.held_success(
            state, undamaged_complete, "ripe_tomato_released_undamaged_in_basket", metrics
        )
