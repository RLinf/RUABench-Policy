from dataclasses import replace
from math import cos, pi, radians

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.progress_score import weighted_score
from ruabench.task.shared.rules import RuleInstance, digit_readable, item_resting, tile_in_slot
from ruabench.task.shared.rules import RuleTask as RuleTask

__all__ = ["Task"]


class DigitArrangementTask(RuleTask):
    task_id = "W-U15"
    instruction = instruction_template("W-U15")
    config_fields = RuleTask.config_fields | {
        "inspection_dwell_s",
        "inspection_tilt_tolerance_deg",
        "inspection_outward_y_offset_m",
        "expert_slot_offset_x_m",
    }

    def validate_config(self):
        super().validate_config()
        if not 0 < self.config.inspection_dwell_s <= 2:
            raise ValueError("inspection_dwell_s must be in (0, 2]")
        inspect_tol = self.config.get("inspection_tilt_tolerance_deg")
        if inspect_tol is not None and not 0 < float(inspect_tol) < 85:
            raise ValueError("inspection_tilt_tolerance_deg must be in (0, 85)")
        try:
            as_float(
                self.config.inspection_outward_y_offset_m,
                "inspection_outward_y_offset_m",
                min_value=0,
                max_value=0.25,
            )
        except ValueError:
            raise ValueError("inspection_outward_y_offset_m must be in [0, 0.25]") from None

        try:
            as_float(
                self.config.expert_slot_offset_x_m,
                "expert_slot_offset_x_m",
                min_value=-0.03,
                max_value=0.03,
            )
        except ValueError:
            raise ValueError("expert_slot_offset_x_m must be within +/-0.03 m") from None

    def sample_episode(self, seed):
        super().sample_episode(seed)
        definitions = []
        for entity in self.definitions:
            if entity.entity_id.startswith("part"):
                params = dict(entity.parameters)
                params["initial_orientation_wxyz"] = (0, 0, 1, 0)
                # Use a world-up grasp anchor on either side of the symmetric tile.
                params.pop("grasp_local_offset_m", None)
                params["support_contacts"] = [
                    *params.get("support_contacts", []),
                    "table_support",
                    "table_slab_support",
                ]
                entity = replace(entity, parameters=params)
            elif entity.entity_id == "carrier0":
                # This task's 4 mm/s velocity drive must remain active throughout
                # inspection; the carrier's motion is part of the task itself.
                entity = replace(entity, parameters={**entity.parameters, "disable_sleep": True})
            definitions.append(entity)
        self.definitions = tuple(definitions)
        self.revealed, self.inspection_since = {}, {}
        self.early_since, self.early_placements = {}, set()
        self.sampled["initial_tile_orientation_wxyz"] = [0, 0, 1, 0]

    def reset(self, context, rng):
        super().reset(context, rng)
        self.revealed.clear()
        self.inspection_since.clear()
        self.early_since.clear()
        self.early_placements.clear()
        for entity in self.definitions:
            if entity.entity_id.startswith("part"):
                context.set_initial_pose(entity.entity_id, entity.position, (0, 0, 1, 0))

    def update(self, state, dt):
        now = state["sim_time_s"]
        inspect_tol = self.config.get("inspection_tilt_tolerance_deg")
        tilt_limit = (
            self.config.upright_tolerance_deg if inspect_tol is None else float(inspect_tol)
        )
        threshold = cos(radians(tilt_limit))
        for i in range(len(self.instance["labels"])):
            name = f"part{i}"
            obj = state["entities"][name]
            rot = obj["rotation"]
            z_pos = obj["position"][2]
            visible = z_pos > 0.8 and rot[2][2] >= threshold
            if inspect_tol is not None:
                # The dual-arm setup can show a raised tile to the front workspace camera.
                visible |= z_pos > 0.85 and (0.94 * rot[0][2] + 0.34 * rot[2][2]) >= 0.5
            elif self.instance["labels"][i] in {"6", "9"}:
                visible &= rot[0][0] >= threshold
            if visible:
                since = self.inspection_since.setdefault(name, now)
                if now - since >= self.config.inspection_dwell_s - 1e-8:
                    self.revealed.setdefault(name, now)
            else:
                self.inspection_since.pop(name, None)
        return super().update(state, dt)

    def expert_targets(self, selector, state, completed, context):
        if selector == "inspect_tiles":
            return [
                {
                    "key": e.entity_id,
                    "object_id": e.entity_id,
                    "return_position_m": list(e.position),
                    # Use the initial arm branch with the next grasp's yaw.
                    # A completed inspection leaves the gripper empty.
                    "neutral_joint_goal": {
                        "joint_names": [f"panda_joint{i}" for i in range(1, 8)],
                        "positions_rad": [
                            0.0,
                            -0.569,
                            0.0,
                            -2.81,
                            0.0,
                            3.037,
                            0.741 - (pi if e.position[1] >= 0 else 0.0),
                        ],
                    },
                }
                for e in sorted(
                    (e for e in self.definitions if e.entity_id.startswith("part")),
                    # Finish each side from outside inward to avoid repeated
                    # empty-hand yaw switches and occupied parking positions.
                    key=lambda e: (e.position[1] >= 0, -abs(e.position[1])),
                )
            ], True
        if selector == "rules" and len(self.revealed) != len(self.instance["labels"]):
            return [], False
        targets, ready = super().expert_targets(selector, state, completed, context)
        if selector == "rules":
            for target in targets:
                target["placement_goal"]["offset"][0] += self.config.expert_slot_offset_x_m
        return targets, ready

    def expert_condition(self, name, state, context, condition):
        if name in {"tile_parked", "tile_edge_parked"}:
            obj = state["entities"][condition["object_id"]]
            # PhysX can distribute the table reaction between its two coincident
            # colliders. Count their actual upward filter forces together, never
            # finger/net contact, horizontal friction, or carrier support.
            vectors = obj.get("support_contact_force_w", {})
            table_support_z = sum(
                vectors.get(support, (0, 0, 0))[2]
                for support in ("table_support", "table_slab_support")
            )
            return (
                (
                    abs(obj["rotation"][0][2])
                    if name == "tile_edge_parked"
                    else obj["rotation"][2][2]
                )
                > 0.98
                and abs(obj["position"][2] - (0.825 if name == "tile_edge_parked" else 0.82))
                < 0.003
                and table_support_z > 0.01
                and sum(v * v for v in obj["velocity"]) < 0.05**2
            )
        if name == "digit_revealed":
            return condition["object_id"] in self.revealed
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name not in {"tile_edge_parking", "tile_parking"}:
            return super().expert_target(name, state, context, step)
        entity = next(e for e in self.definitions if e.entity_id == step["object_id"])
        return {
            "position": [
                entity.position[0],
                entity.position[1]
                + (1 if entity.position[1] >= 0 else -1)
                * self.config.inspection_outward_y_offset_m,
                0.8,
            ],
            "floor_z": 0.8,
            "velocity": [0, 0, 0],
            "placement_orientation_wxyz": (
                [2**-0.5, 0, 2**-0.5, 0] if name == "tile_edge_parking" else [1, 0, 0, 0]
            ),
        }

    def scoring_seat(self, state, item_id, slot_index):
        binding = self.bindings[slot_index]
        key = (item_id, slot_index)
        if key in self.early_placements:
            # A tap or momentary loss of support does not remove a tile.
            if not tile_in_slot(state, item_id, binding, overlap=True):
                self.early_placements.remove(key)
            return False
        if not item_resting(state, item_id, binding):
            self.early_since.pop(key, None)
            return False
        if len(self.revealed) < len(self.instance["labels"]) or key in self.early_since:
            # A release before the final reveal may finish settling just after it.
            now = state["sim_time_s"]
            since = self.early_since.setdefault(key, now)
            if now - since >= self.config.required_dwell_s - 1e-8:
                self.early_placements.add(key)
                self.early_since.pop(key)
            return False
        return digit_readable(state, item_id)

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        for i in range(len(self.instance["labels"])):
            name = f"part{i}"
            height = state["entities"][name]["position"][2]
            if height < 0.65:
                self.outcome = TaskResult(
                    TaskStatus.FAILURE,
                    "object_lost",
                    metrics={"object_id": name, "height_m": height},
                )
                return self.outcome
        # Scoring retains ground truth; exposed labels are gated by inspection.
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        return super().evaluate(score_state)

    def state_fields(self):
        fields = super().state_fields()
        fields["rule"]["labels"] = [
            label if f"part{i}" in self.revealed else None
            for i, label in enumerate(self.instance["labels"])
        ]
        fields["inspection"] = {"revealed_tiles": dict(self.revealed)}
        return fields

    def video_labels(self, state):
        labels = [
            label if f"part{i}" in self.revealed else "?"
            for i, label in enumerate(self.instance["labels"])
        ]
        return (
            f"W-U15 t={state['sim_time_s']:.2f}s | Turn over every tile, then form the largest number",
            f"Inspected digits: {labels} | revealed {len(self.revealed)}/4",
            "Exactly one released, face-up tile per tray; original support and dwell checks apply",
        )


class Task(DigitArrangementTask):
    run_to_task_terminal = True
    subtask_weights = {"revealed": 20, "selected": 15, "positions": 45, "success": 20}

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        # Use the same timed seat check for partial credit and native success.
        # The public observation only exposes labels already revealed to the agent.
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        result, arrangement = self.evaluate_placements(score_state, score_failure_frame=True)
        for i in range(len(self.instance["labels"])):
            name = f"part{i}"
            height = state["entities"][name]["position"][2]
            if height < 0.65:
                result = TaskResult(
                    TaskStatus.FAILURE,
                    "object_lost",
                    metrics={"object_id": name, "height_m": height},
                )
                break

        expected = {slot: item for item, slot in RuleInstance.solve(self.instance)}
        selected = set(arrangement.values()).intersection(expected.values())
        correct = {slot for slot, item in expected.items() if arrangement.get(slot) == item}
        weights = self.subtask_weights
        tile_count = len(self.instance["labels"])
        score, points = weighted_score(
            result.status,
            weights,
            {
                "revealed": len(self.revealed) == tile_count,
                "selected": len(selected) == len(expected),
                "positions": len(correct) == len(expected),
                "success": result.status == TaskStatus.SUCCESS,
            },
            {
                "revealed": weights["revealed"] * len(self.revealed) // tile_count,
                "selected": weights["selected"] * len(selected) // len(expected),
                "positions": weights["positions"] * len(correct) // len(expected),
            },
        )
        details = dict(result.metrics)
        for i in range(len(self.instance["labels"])):
            details[f"part{i}_revealed"] = f"part{i}" in self.revealed
            details[f"part{i}_selected"] = i in selected
        for slot in expected:
            details[f"slot{slot}_item_index"] = arrangement.get(slot, -1)
            details[f"slot{slot}_correct"] = slot in correct
        scored = TaskResult(result.status, result.reason, {**details, **points}, score)
        if scored.status != TaskStatus.RUNNING:
            self.outcome = scored
        return scored
