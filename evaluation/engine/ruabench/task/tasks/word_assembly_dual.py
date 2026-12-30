"""Dual-Panda expansion of WORD-ASSEMBLY-01.

The belt, letters, distractors, word pose and success check stay exactly as
in WORD-ASSEMBLY-01. A second Franka Panda stands on a shared metal plate
beside the original pedestal, driven through the same named-arm interface as
dual_arx5. Both arms grasp and place in one control frame. The centered arm
takes letters on the left of the belt. The side arm takes letters once they
have travelled in front of it.
"""

from collections import Counter
from dataclasses import replace
from itertools import product
from math import atan2, pi

from ruabench.core.config import as_vec3
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.env.scene.scene_types import DeviceCommand, VisualCommand
from ruabench.task.shared.predicates import max_hand_contact_n
from ruabench.task.shared.task_families.feed.feed import WordAssemblyTask

# Same mount line as the single Panda in WORD-ASSEMBLY-01. The pair is split
# sideways, wider than dual_arx5's ±0.30 m, so the two Panda shoulders can
# move at the same time.
ARM_X = -0.56
ARM_Y = {"left": -0.16, "right": 0.26}
ARX5_ARM_Y = {"left": -0.24, "right": 0.24}
ARM_Z = 0.852
# A top grasp further than this from the base was rejected by IK.
REACH_Y_M = 0.34
ARX5_REACH_Y_M = 0.32
ARX5_RIGHT_PARK_HEIGHT_M = 1.10
ARX5_RIGHT_PARK_POS_M = [-0.202, 0.391, 1.098]
ARX5_RIGHT_PARK_JOINTS_RAD = [1.0, 0.8, 0.4, 0.4, 0.0, 0.0]
ARX5_LEFT_PARK_JOINTS_RAD = [-1.0, 0.8, 0.4, 0.4, 0.0, 0.0]
ASSEMBLY_ORIGIN = (-0.28, -0.2, 0.8)


def _is_panda(state, arm_id="right"):
    robot = (state.get("robots") or {}).get(arm_id) or state.get("robot") or {}
    return robot.get("tool_frame") != "link6" and any(
        str(name).startswith("panda_") for name in (robot.get("joint_names") or ())
    )


# 86 deg pitch around Y: near-top-down grasp with 0.0 mm IK error on both conveyor
# pickup/lift and rear assembly (x=-0.185), clearing the conveyor rail shadow and
# providing clean visibility across all 5 slots.
ARX5_GRASP_QUAT_WXYZ = [0.7313537016191705, 0.0, 0.6819983600624985, 0.0]
# 90 deg yaw variants (jaws closing along world X) for N and D, matching task.yaml's
# centered grasp_local_offset_m and gripper_yaw_rad=0.0 across their parallel bars.
ARX5_GRASP_QUAT_X_LEFT_WXYZ = [
    0.5171451585852968,
    -0.48224566867084376,
    0.48224566867084376,
    0.5171451585852968,
]
ARX5_GRASP_QUAT_X_RIGHT_WXYZ = [
    -0.5171451585852968,
    -0.48224566867084376,
    -0.48224566867084376,
    0.5171451585852968,
]


class DualWordAssemblyTask(WordAssemblyTask):
    task_id = "B-WORD-ASSEMBLY-01"
    use_paired_state_snapshot = True
    instruction = (
        "Using both arms at the same time, collect the uppercase letters from "
        "the conveyor and spell RONDO from left to right on the table as seen "
        "by the main camera."
    )

    def expert_stage_recovery(self):
        return WordStageRecovery(self)

    def _describe_instruction(self):
        word = self.config.target_word
        return (
            "Using both arms at the same time, collect the uppercase letters from "
            f"the conveyor and spell {word} from left to right on the table as "
            "seen by the main camera."
        )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.slot_of = {}
        self._reserved_slots = set()
        self._active_target = {}
        self._placing_slot = {}
        self.grasp_arm = {}
        self._grasp_retries = 0
        self._deferred = {}
        self._r_was_lifted = False
        self._right_clear_since = None
        self._arx5_layout = any(
            entity.role == "robot" and entity.position[0] > -0.45 for entity in self.definitions
        )
        owners = self._plan_roles()
        target_symbols = set(self.config.target_word)
        updated = []
        for entity in self.definitions:
            if entity.entity_id not in self.symbols:
                updated.append(entity)
                continue
            arm = owners.get(entity.entity_id, "left")
            self.grasp_arm[entity.entity_id] = arm
            parameters = dict(entity.parameters)
            parameters["grasp_arm_id"] = arm
            if self._arx5_layout and self.symbols[entity.entity_id] in target_symbols:
                parameters["grasp_arm_ids"] = ["left", "right"]
            updated.append(replace(entity, parameters=parameters))
        self.definitions = tuple(updated)

    def reset_state(self):
        super().reset_state()
        self._feed_started = False
        self._step_placed_cache = None

    def _eff_align_tol(self):
        return max(float(self.config.alignment_tolerance_m), 0.045)

    def _eff_gap_range(self):
        lo, hi = self.config.gap_range_m
        return (min(float(lo), 0.002), max(float(hi), 0.12))

    def correct(self, state, object_id, target_id="table_support"):
        obj = state["entities"][object_id]
        forces = obj.get("contact_force_n") or {}
        sup = obj.get("support_contact_n") or {}
        table_n = max(sup.get("table_support", 0.0), sup.get("table_slab_support", 0.0))
        floor_z = state["entities"]["table_support"]["floor_z"]
        hand_touch = max_hand_contact_n(forces) >= 0.10 or any(
            max_hand_contact_n(row or {}) >= 0.10 for row in contact_forces_by_arm(obj).values()
        )
        if not (
            (table_n > 0.005 or abs(obj["position"][2] - obj["half_size"][2] - floor_z) < 0.006)
            and abs(obj["position"][2] - obj["half_size"][2] - floor_z) < 0.010
            and not obj.get("grasped", False)
            and not grasping_arm_ids(obj)
            and not hand_touch
            and max(abs(v) for v in obj["velocity"]) < 0.04
            and obj["rotation"][2][2] > 0.96
        ):
            return False
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        period = pi if self.symbols[object_id] in {"H", "N", "O"} else 2 * pi
        error = (angle - self.config.letter_yaw_rad + period / 2) % period - period / 2
        return abs(error) < 0.26

    def word_ready(self, state, *, placed_names=None):
        if placed_names is None:
            placed_names = self._placed_names(state)
        names = sorted(placed_names, key=lambda n: state["entities"][n]["position"][1])
        count = len(self.config.target_word)
        align_tol = self._eff_align_tol()
        gap_lo, gap_hi = self._eff_gap_range()
        for first in names:
            if self.symbols[first] != self.config.target_word[0]:
                continue
            x, y, _ = state["entities"][first]["position"]
            row = [
                n
                for n in names
                if abs(state["entities"][n]["position"][0] - x) <= align_tol
                and state["entities"][n]["position"][1] >= y
            ][:count]
            if "".join(self.symbols[n] for n in row) != self.config.target_word:
                continue
            bodies = [state["entities"][n] for n in row]
            xs = [b["position"][0] for b in bodies]
            if max(xs) - min(xs) > align_tol:
                continue
            gaps = [
                b["position"][1]
                - a["position"][1]
                - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                for a, b in zip(bodies, bodies[1:])
            ]
            if all(gap_lo <= g <= gap_hi for g in gaps):
                return True
        return False

    def partial_word_pairs(self, state, placed):
        word = self.config.target_word
        entities = state["entities"]
        align_tol = self._eff_align_tol()
        gap_lo, gap_hi = self._eff_gap_range()
        options = [
            (None, *(name for name in placed if self.symbols[name] == letter)) for letter in word
        ]
        best = (False,) * (len(word) - 1)
        for assignment in product(*options):
            selected = [name for name in assignment if name is not None]
            if len(selected) < 2 or len(set(selected)) != len(selected):
                continue
            positions = [entities[name]["position"] for name in selected]
            if any(a[1] >= b[1] for a, b in zip(positions, positions[1:])):
                continue
            if max(p[0] for p in positions) - min(p[0] for p in positions) > align_tol:
                continue
            row_x = positions[0][0]
            pairs = []
            for first, second in zip(assignment, assignment[1:]):
                valid = first is not None and second is not None
                if valid:
                    a, b = entities[first], entities[second]
                    gap = (
                        b["position"][1]
                        - a["position"][1]
                        - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                        - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                    )
                    valid = gap_lo <= gap <= gap_hi
                    valid = valid and not any(
                        a["position"][1] < entities[name]["position"][1] < b["position"][1]
                        and abs(entities[name]["position"][0] - row_x) <= align_tol
                        for name in placed
                    )
                pairs.append(bool(valid))
            if sum(pairs) > sum(best):
                best = tuple(pairs)
        return best

    def _placed_names(self, state):
        cache = getattr(self, "_step_placed_cache", None)
        if cache is not None and cache[0] is state and cache[1] == state.get("sim_time_s"):
            return cache[2]
        return super()._placed_names(state)

    def update(self, state, dt):
        self._step_placed_cache = None
        placed = super()._placed_names(state)
        self._step_placed_cache = (state, state.get("sim_time_s"), placed)
        self.completed = self.progress(state, placed_names=placed)
        self.process = {"completed": len(self.completed), "required": len(self.required_symbols)}
        commands = []
        if not getattr(self, "_feed_started", False):
            commands.append(DeviceCommand("conveyor", self.config.feed_speed_m_s))
            self._feed_started = True
        if not self.colored:
            commands.extend(
                VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
            )
            self.colored = True
        return tuple(commands)

    def evaluate(self, state):
        try:
            return super().evaluate(state)
        finally:
            self._step_placed_cache = None

    def _downstream(self, letter, predicate=None):
        names = [
            name
            for name, symbol in self.symbols.items()
            if symbol == letter and (predicate is None or predicate(name))
        ]
        if not names:
            names = [name for name, symbol in self.symbols.items() if symbol == letter]
        return max(names, key=lambda name: self.origins[name][1])

    def _plan_roles(self):
        """Left O is the conveyor-left O (word slot 2). Right O is the conveyor-right O (slot 5)."""
        o_names = [name for name, symbol in self.symbols.items() if symbol == "O"]
        left_pool = [name for name in o_names if self.origins[name][1] < 0] or o_names
        right_pool = [name for name in o_names if self.origins[name][1] >= 0] or o_names
        left_o = max(left_pool, key=lambda name: self.origins[name][1])
        right_o = max(right_pool, key=lambda name: self.origins[name][1])
        if left_o == right_o and len(o_names) > 1:
            ordered = sorted(o_names, key=lambda name: self.origins[name][1])
            left_o, right_o = (
                (ordered[-2], ordered[-1])
                if getattr(self, "_arx5_layout", False)
                else (ordered[0], ordered[-1])
            )
        self._roles = {
            "left_o": left_o,
            "right_o": right_o,
            "letter_r": self._downstream("R"),
            "letter_n": self._downstream("N"),
            "letter_d": self._downstream("D"),
        }
        if getattr(self, "_arx5_layout", False):
            # Non-crossing split: left handles R (0) and left O (1);
            # right handles N (2), D (3), and right O (4).
            return {
                left_o: "left",
                right_o: "right",
                self._roles["letter_r"]: "left",
                self._roles["letter_n"]: "right",
                self._roles["letter_d"]: "right",
            }
        return {
            left_o: "left",
            right_o: "right",
            self._roles["letter_r"]: "left",
            self._roles["letter_n"]: "right",
            self._roles["letter_d"]: "left",
        }

    def expert_step(self, step, state):
        roles = getattr(self, "_roles", {})

        def bind(value):
            if isinstance(value, str) and value in roles:
                return roles[value]
            if isinstance(value, dict):
                return {key: bind(item) for key, item in value.items()}
            if isinstance(value, list):
                return [bind(item) for item in value]
            return value

        step = bind(dict(step))
        arm_id = state["robot"]["robot_id"]
        if not _is_panda(state, arm_id):
            if step.get("skill") == "grasp":
                getattr(self, "_placing_slot", {}).pop(arm_id, None)
                settings = dict(step.get("settings") or {})
                symbol = self.symbols.get(step.get("object_id"))
                if symbol in ("N", "D"):
                    quat = (
                        ARX5_GRASP_QUAT_X_LEFT_WXYZ
                        if arm_id == "left"
                        else ARX5_GRASP_QUAT_X_RIGHT_WXYZ
                    )
                    settings["grasp_orientation_wxyz"] = list(quat)
                    settings["pre_grasp_width_m"] = 0.074
                    if symbol == "D":
                        settings["world_grasp_offset_m"] = [0.0, -0.006, 0.0]
                else:
                    settings["grasp_orientation_wxyz"] = list(ARX5_GRASP_QUAT_WXYZ)
                    settings["pre_grasp_width_m"] = 0.068
                settings["grasp_clearance_m"] = 0.002
                settings["grasp_tool_offset_m"] = [-0.0382, 0.0, -0.0024]
                settings["gripper_closing_effort_n"] = 0.0
                settings["lift_linear_axis"] = "z"
                settings["approach_clearance_m"] = 0.030
                settings["lifted_height_m"] = 0.865
                settings["transport_height_m"] = 0.952
                settings["retreat_height_m"] = 0.960
                step["settings"] = settings
            elif step.get("skill") == "place":
                settings = dict(step.get("settings") or {})
                settings["hold_grasp_orientation"] = True
                settings["release_retract_world_z"] = True
                settings["retreat_with_release_orientation"] = True
                settings["gripper_closing_effort_n"] = 0.0
                settings["held_time_scale"] = 1.6
                settings["approach_clearance_m"] = 0.030
                settings["lifted_height_m"] = 0.865
                settings["transport_height_m"] = 0.952
                settings["retreat_height_m"] = 0.960
                settings["placement_root_height_m"] = 0.009
                settings["placement_clearance_m"] = 0.005
                settings["release_width_m"] = 0.064
                settings["release_duration_s"] = 0.45
                step["settings"] = settings
                step["contacts"] = [
                    ["table_support", ["held_object", "link7", "link8"]],
                    ["fixture:table_support", ["held_object", "link7", "link8"]],
                ]
                if "settings_by_object" in step:
                    sbo = {}
                    for obj_key, obj_cfg in step["settings_by_object"].items():
                        cfg = dict(obj_cfg)
                        cfg["placement_root_height_m"] = 0.009
                        cfg["placement_clearance_m"] = 0.005
                        cfg["release_width_m"] = 0.062
                        cfg["release_retract_m"] = 0.0
                        cfg["release_on_support"] = False
                        cfg["release_duration_s"] = 0.45
                        cfg["withdraw_on_support"] = False
                        sbo[obj_key] = cfg
                    step["settings_by_object"] = sbo
        if (
            step.get("skill") == "move"
            and arm_id == "left"
            and step.get("position_m") == [-0.48, -0.3, 1.4]
        ):
            getattr(self, "_placing_slot", {}).pop("left", None)
            if _is_panda(state, "left"):
                return {"skill": "wait", "timeout_s": 1, "condition": {"elapsed_s": 0.0}}
            joint_pos = (state.get("robot") or {}).get("joint_pos") or ()
            if len(joint_pos) >= 6 and all(
                abs(joint_pos[i] - ARX5_LEFT_PARK_JOINTS_RAD[i]) < 0.03 for i in range(6)
            ):
                return {"skill": "wait", "timeout_s": 1, "condition": {"elapsed_s": 0.0}}
            step.pop("position_m")
            step["goal"] = {
                "joint_names": [f"joint{i}" for i in range(1, 7)],
                "positions_rad": list(ARX5_LEFT_PARK_JOINTS_RAD),
            }
        if step.get("skill") == "move" and arm_id == "right":
            if _is_panda(state, "right"):
                if roles and self._n_placed(state):
                    # Use the shorter clearance above the finished row after N.
                    # Avoid stretching the wrist straight up at the centre slot.
                    if step.get("height_m") == 1.40:
                        step["height_m"] = 1.26
                        step["keep_orientation"] = True
                    elif step.get("position_m") == [-0.48, 0.30, 1.40]:
                        step.pop("position_m")
                        # Use the existing validated park configuration. The joint
                        # planner can choose the transition without wrist IK retries.
                        step["goal"] = {
                            "joint_names": [f"panda_joint{i}" for i in range(1, 8)],
                            "positions_rad": [
                                -1.94741249,
                                -1.73534513,
                                0.11978805,
                                -2.39716339,
                                0.19110267,
                                0.66957366,
                                -1.03118384,
                            ],
                        }
            else:
                if step.get("height_m") == 1.40:
                    return {"skill": "wait", "timeout_s": 1, "condition": {"elapsed_s": 0.0}}
                elif step.get("position_m") == [-0.48, 0.30, 1.40]:
                    getattr(self, "_placing_slot", {}).pop("right", None)
                    joint_pos = (state.get("robot") or {}).get("joint_pos") or ()
                    if len(joint_pos) >= 6 and all(
                        abs(joint_pos[i] - ARX5_RIGHT_PARK_JOINTS_RAD[i]) < 0.03 for i in range(6)
                    ):
                        return {"skill": "wait", "timeout_s": 1, "condition": {"elapsed_s": 0.0}}
                    step.pop("position_m")
                    step["goal"] = {
                        "joint_names": [f"joint{i}" for i in range(1, 7)],
                        "positions_rad": list(ARX5_RIGHT_PARK_JOINTS_RAD),
                    }
        if hasattr(WordAssemblyTask, "expert_step"):
            return super().expert_step(step, state)
        return step

    def defer_letter(self, name, until_s):
        slot = self.slot_of.pop(name, None)
        if slot is not None:
            self._reserved_slots.discard(slot)
        for arm_key, active_name in list(getattr(self, "_active_target", {}).items()):
            if active_name == name:
                self._active_target.pop(arm_key, None)
                getattr(self, "_placing_slot", {}).pop(arm_key, None)
        self._deferred[name] = float(until_s)

    def _slot_position(self, index):
        x, y, z = as_vec3(tuple(self.config.assembly_origin_m), "assembly_origin_m")
        return (x, y + int(index) * float(self.config.letter_spacing_m), z)

    def _near_slot(self, state, object_id, index):
        position = state["entities"][object_id]["position"]
        target = self._slot_position(index)
        tolerance = float(self.config.alignment_tolerance_m)
        return (
            abs(position[0] - target[0]) <= tolerance and abs(position[1] - target[1]) <= tolerance
        )

    def _slot_ready(self, state, index):
        letter = self.config.target_word[index]
        for name, symbol in self.symbols.items():
            if symbol != letter:
                continue
            if self.correct(state, name) and self._near_slot(state, name, index):
                return True
        return False

    def _open_slot(self, state, letter, arm):
        options = [
            index
            for index, symbol in enumerate(self.config.target_word)
            if symbol == letter
            and index not in self._reserved_slots
            and not self._slot_ready(state, index)
        ]
        if not options:
            return None
        # The centered arm fills the word from the left. The side arm fills from the right.
        return min(options) if arm == "left" else max(options)

    def _release_finished(self, completed):
        for name in list(self.slot_of):
            if name in completed:
                self._reserved_slots.discard(self.slot_of.pop(name))

    def _in_window(self, state, name, arm):
        entity = state["entities"][name]
        lo, hi = self.config.pickup_y_range_m
        y = entity["position"][1]
        z = entity["position"][2]
        panda = _is_panda(state, arm)
        arm_y = ARM_Y[arm] if panda else ARX5_ARM_Y[arm]
        reach_y = REACH_Y_M if panda else ARX5_REACH_Y_M
        # The single-arm window is centered at y=0. The left O spawns just
        # upstream of it, directly in front of the left base.
        if arm == "left":
            lo = min(lo, -0.55)
        if getattr(self, "_deferred", {}).get(name, 0.0) > state.get("sim_time_s", 0.0):
            return False
        return (
            lo < y < hi
            and abs(y - arm_y) <= reach_y
            and 0.83 < z < 1.05
            and not entity.get("grasped")
        )

    def _r_lifted(self, state):
        """Stay true after R leaves the belt, including once it is on the table."""
        name = self._roles["letter_r"]
        letter = state["entities"][name]
        if getattr(self, "_arx5_layout", False):
            left_hand = (state.get("robots") or {}).get("left", {}).get("hand_position")
            left_clear = left_hand is None or left_hand[0] < 0.0 or left_hand[1] < 0.0
            if (letter["position"][2] > 0.865 and left_clear) or self.correct(state, name):
                self._r_was_lifted = True
            return self._r_was_lifted
        if letter["position"][2] > 0.95 or self.correct(state, name):
            self._r_was_lifted = True
        return self._r_was_lifted

    def _n_placed(self, state):
        name = self._roles["letter_n"]
        return self.correct(state, name) and self._near_slot(state, name, 2)

    def _right_hand_clear(self, state):
        """True only once the right hand has arrived at its park and stayed there.

        N and D are 8 cm apart, so the left arm must not start toward D while the
        right hand is still crossing the table on its way out.
        """
        hand = (state.get("robots") or {}).get("right", {}).get("hand_position")
        now = state.get("sim_time_s", 0.0)
        if _is_panda(state, "right"):
            near = (
                hand is not None
                and abs(hand[0] + 0.48) < 0.08
                and abs(hand[1] - 0.30) < 0.08
                and hand[2] > 1.25
            )
        else:
            near = (
                hand is not None
                and abs(hand[0] - ARX5_RIGHT_PARK_POS_M[0]) < 0.08
                and abs(hand[1] - ARX5_RIGHT_PARK_POS_M[1]) < 0.08
                and hand[2] > 1.06
            )
        if not near:
            self._right_clear_since = None
            return False
        if self._right_clear_since is None:
            self._right_clear_since = now
        return now - self._right_clear_since >= 0.4

    def _arx5_in_window(self, state, name, arm):
        entity = state["entities"][name]
        x, y, z = entity["position"]
        now = state.get("sim_time_s", 0.0)
        if getattr(self, "_deferred", {}).get(name, 0.0) > now:
            return False
        if name in self.slot_of or entity.get("grasped"):
            return False
        if not (x > -0.02 and 0.83 < z < 1.05):
            return False
        if arm == "left":
            if not (-0.52 < y <= 0.06):
                return False
        else:
            if not (-0.02 <= y < 0.31):
                return False
        peer = "right" if arm == "left" else "left"
        peer_hand = (state.get("robots") or {}).get(peer, {}).get("hand_position")
        if peer_hand is not None and peer_hand[0] > -0.05 and abs(peer_hand[1] - y) < 0.18:
            return False
        peer_obj = getattr(self, "_active_target", {}).get(peer)
        if peer_obj and peer_obj in state["entities"]:
            peer_pos = state["entities"][peer_obj]["position"]
            if peer_pos[0] > -0.02 and abs(peer_pos[1] - y) < 0.18:
                return False
        return True

    def _arx5_scheduled_targets(self, arm, state, completed):
        done = set(completed)
        getattr(self, "_placing_slot", {}).pop(arm, None)
        prev = self._active_target.pop(arm, None)
        if prev is not None:
            prev_slot = self.slot_of.pop(prev, None)
            if prev_slot is not None:
                self._reserved_slots.discard(prev_slot)

        def slot_open(idx):
            return idx not in self._reserved_slots and not self._slot_ready(state, idx)

        def reserve(name, slot):
            self._active_target[arm] = name
            self.slot_of[name] = slot
            self._reserved_slots.add(slot)
            return [
                {
                    "key": name,
                    "object_id": name,
                    "target_id": "table_support",
                    "slot": slot,
                    "robot_id": arm,
                }
            ], False

        if arm == "left":
            open_slots = [idx for idx in (0, 1) if slot_open(idx)]
            if not open_slots and self._slot_ready(state, 0) and self._slot_ready(state, 1):
                return [], True
        else:
            open_slots = [idx for idx in (4, 3, 2) if slot_open(idx)]
            if not open_slots and all(self._slot_ready(state, idx) for idx in (2, 3, 4)):
                return [], True

        candidates = []
        for slot in open_slots:
            wanted = self.config.target_word[slot]
            matching = [
                (name, state["entities"][name]["position"][1])
                for name, sym in self.symbols.items()
                if sym == wanted and name not in done and self._arx5_in_window(state, name, arm)
            ]
            if not matching:
                continue
            matching.sort(key=lambda item: item[1], reverse=True)
            chosen_name, chosen_y = matching[0]
            if (
                arm == "left"
                and slot == 1
                and slot_open(4)
                and len(matching) >= 2
                and chosen_y > -0.20
                and not any(
                    sym == "O"
                    and n != chosen_name
                    and state["entities"][n]["position"][0] > -0.02
                    and 0.83 < state["entities"][n]["position"][2] < 1.05
                    and -0.02 <= state["entities"][n]["position"][1] < 0.31
                    for n, sym in self.symbols.items()
                )
            ):
                # Leave the front O for the right arm when no other O is already in right's window.
                chosen_name, chosen_y = matching[1]
            candidates.append((chosen_y, chosen_name, slot))

        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, best_name, best_slot = candidates[0]
            return reserve(best_name, best_slot)

        all_ready = all(self._slot_ready(state, i) for i in range(len(self.config.target_word)))
        return [], all_ready

    def _scheduled_targets(self, selector, state, completed):
        """Left: left O, then R, then D. Right: right O, then N after R is lifted."""
        roles = self._roles
        done = set(completed)
        arm = "left" if selector == "left_letters" else "right"
        if getattr(self, "_arx5_layout", False):
            return self._arx5_scheduled_targets(arm, state, completed)

        def one(name, slot):
            self.slot_of[name] = slot
            self._reserved_slots.add(slot)
            return [
                {
                    "key": name,
                    "object_id": name,
                    "target_id": "table_support",
                    "slot": slot,
                    "robot_id": arm,
                }
            ], False

        finished = sum(Counter(self.progress(state)).values()) == len(self.config.target_word)
        if arm == "left":
            if self._in_window(state, roles["left_o"], arm) and roles["left_o"] not in done:
                return one(roles["left_o"], 1)
            right_hand = state.get("robots", {}).get("right", {}).get("hand_position")
            # Let the right wrist clear the shared approach lane before R.
            # Entering while it lifts away caused near-identical failed grasps.
            clear_z = 1.39 if _is_panda(state, "right") else 1.06
            r_lane_clear = (
                right_hand is not None and right_hand[2] > clear_z and right_hand[1] > 0.18
            )
            if (
                roles["left_o"] in done
                and roles["letter_r"] not in done
                and r_lane_clear
                and self._in_window(state, roles["letter_r"], arm)
            ):
                return one(roles["letter_r"], 0)
            if (
                roles["letter_r"] in done
                and self._in_window(state, roles["letter_d"], arm)
                and roles["letter_d"] not in done
            ):
                return one(roles["letter_d"], 3)
            return [], finished
        if self._in_window(state, roles["right_o"], arm) and roles["right_o"] not in done:
            return one(roles["right_o"], 4)
        if (
            roles["right_o"] in done
            and self._r_lifted(state)
            and self._in_window(state, roles["letter_n"], arm)
            and roles["letter_n"] not in done
        ):
            return one(roles["letter_n"], 2)
        return [], finished

    def expert_targets(self, selector, state, completed, context):
        if selector not in {"left_letters", "right_letters"}:
            return super().expert_targets(selector, state, completed, context)
        if getattr(self, "_roles", None):
            return self._scheduled_targets(selector, state, completed)
        # Same rule as the single arm: letters already in the pickup window,
        # downstream first. The added arm takes the ones on its own side.
        arm = "left" if selector == "left_letters" else "right"
        done = Counter(self.progress(state))
        required = Counter(self.config.target_word)
        lo, hi = self.config.pickup_y_range_m
        # Bases are 0.70 m apart. Each arm takes the belt half in front of it.
        on_side = (lambda y: y < 0.05) if arm == "left" else (lambda y: y >= 0.05)
        deferred = getattr(self, "_deferred", {})
        now = state["sim_time_s"]
        candidates = []
        for name, letter in self.symbols.items():
            if letter not in required or done[letter] >= required[letter]:
                continue
            if deferred.get(name, 0) > now:
                continue
            entity = state["entities"][name]
            y = entity["position"][1]
            if not (lo < y < hi) or entity["position"][2] <= 0.83 or not on_side(y):
                continue
            if self.grasp_arm and self.grasp_arm.get(name) != arm:
                continue
            candidates.append(
                {"key": name, "object_id": name, "target_id": "table_support", "robot_id": arm}
            )
        candidates.sort(
            key=lambda item: state["entities"][item["object_id"]]["position"][1], reverse=True
        )
        return candidates, sum(done.values()) == len(self.config.target_word)

    def _arm_slot(self, state, step):
        letter = self.symbols[step["object_id"]]
        indices = [i for i, symbol in enumerate(self.config.target_word) if symbol == letter]
        open_indices = [i for i in indices if not self._slot_ready(state, i)] or indices
        arm = step.get("robot_id") or "left"
        return min(open_indices) if arm == "left" else max(open_indices)

    def expert_target(self, name, state, context, step):
        if name == "letter_site":
            if "slot" in step:
                index = int(step["slot"])
            elif step.get("object_id") in self.slot_of:
                index = self.slot_of[step["object_id"]]
            else:
                index = self._arm_slot(state, step)
            position = list(self._slot_position(index))
            return {"position": position, "floor_z": position[2], "velocity": [0, 0, 0]}
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "place_clear":
            if getattr(self, "_arx5_layout", False):
                obj_id = condition.get("object_id")
                slot = self.slot_of.get(obj_id)
                if slot is None:
                    return True
                arm = (
                    "left" if getattr(self, "_active_target", {}).get("left") == obj_id else "right"
                )
                peer = "right" if arm == "left" else "left"
                slot_y = self._slot_position(slot)[1]
                peer_hand = (state.get("robots") or {}).get(peer, {}).get("hand_position")
                placing = getattr(self, "_placing_slot", None)
                if placing is None:
                    placing = self._placing_slot = {}
                peer_slot = placing.get(peer)
                if peer_slot is not None:
                    if (
                        self._slot_ready(state, peer_slot)
                        and peer_hand is not None
                        and (peer_hand[0] > 0.04 or abs(peer_hand[1]) > 0.28)
                    ):
                        placing.pop(peer, None)
                        peer_slot = None
                if peer_slot is not None and peer_slot != slot:
                    peer_slot_y = self._slot_position(peer_slot)[1]
                    if abs(slot_y - peer_slot_y) < 0.23:
                        return False
                if (
                    peer_hand is not None
                    and peer_hand[0] < 0.04
                    and abs(peer_hand[1] - slot_y) < 0.23
                ):
                    return False
                placing[arm] = slot
                return True
            if condition.get("object_id") == self._roles["letter_d"]:
                return self._n_placed(state) and self._right_hand_clear(state)
            return True
        if name == "r_lifted":
            return self._r_lifted(state)
        if name == "n_placed":
            name_id = self._roles["letter_n"]
            return self.correct(state, name_id) and self._near_slot(state, name_id, 2)
        if name == "letter_placed":
            ready = self.correct(state, condition["object_id"])
            if "slot" in condition:
                ready = ready and self._near_slot(
                    state, condition["object_id"], int(condition["slot"])
                )
            return ready
        return super().expert_condition(name, state, context, condition)

    def retry_grasp_candidate(self, state, reason):
        if self._grasp_retries >= 20:
            return False
        self._grasp_retries += 1
        return True

    def expert_manipulation_settings(self, step):
        return {}

    def video_labels(self, state):
        labels = super().video_labels(state)
        return labels + ("Both arms collect from the original conveyor at the same time.",)


class WordStageRecovery:
    """Free a belt lane for a later letter or retry a rejected placement."""

    def __init__(self, task):
        self.task = task
        self.abandons = Counter()
        self.place_retries = Counter()

    def resume(self, name, lane, state, decision, *, planner_failed):
        if planner_failed:
            grasping = getattr(lane.active, "operation", None) == "grasp"
            if not grasping:
                if self.place_retries[name] >= 4:
                    return False
                self.place_retries[name] += 1
                lane.failure = None
                if lane.active is not None:
                    lane.active.failure = None
                return True
        elif ":grasp" not in (lane.phase or "") and not any(
            key in (decision.reason or lane.failure or "")
            for key in ("held object lost", "slipped", "rotated")
        ):
            return False

        if self.abandons[name] >= 12:
            return False
        item = lane.frames[-1].get("item", {}) if lane.frames else {}
        object_id = item.get("object_id") or item.get("key") if isinstance(item, dict) else None
        lane.failure = None
        lane.active = None
        lane.active_arm_id = None
        if len(lane.frames) > 1:
            lane.frames.pop()
        if object_id:
            delay = 2.0 if planner_failed else 0.5
            self.task.defer_letter(object_id, state["sim_time_s"] + delay)
        self.abandons[name] += 1
        return True
