import json as json
import sys as _sys
from copy import deepcopy as deepcopy
from dataclasses import dataclass, field
from dataclasses import replace as replace
from functools import lru_cache
from math import acos as acos
from math import atan2, cos, pi, sin, sqrt
from math import hypot as hypot
from typing import ClassVar

import numpy as np  # noqa: F401 -- original facade binding
from omegaconf import OmegaConf as OmegaConf

from ruabench.core.config import as_float, as_vec
from ruabench.core.geom import quat_from_yaw as quat_from_yaw
from ruabench.core.geom import quat_mul as multiply  # noqa: F401 -- original facade binding
from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D as Region2D
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.objects import rotation_matrix as rotation_matrix
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import EntitySpec as EntitySpec
from ruabench.env.scene.scene_types import VisualCommand as VisualCommand
from ruabench.env.scene.scene_types import configured_entities as configured_entities
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.base import copy_state_fields
from ruabench.task.registry import public_task_id as public_task_id
from ruabench.task.shared.assembly import AssemblyTask as AssemblyTask
from ruabench.task.shared.assembly import touching as touching
from ruabench.task.shared.assembly import touching_paths as touching_paths
from ruabench.task.shared.progress_score import weighted_score
from ruabench.task.shared.subtask_score import measured_progress
from ruabench.task.shared.task_families import w_u08_layout as _layout
from ruabench.task.shared.task_families import w_u08_print as _print
from ruabench.task.shared.task_families import w_u08_scoring as _scoring

# Dispatch through the original module so patches to its globals still take effect.
_facade = _sys.modules[__name__]

__all__ = [
    "DOCUMENTS",
    "DualStampTask",
    "EDGE_M",
    "PAPER_HALF_M",
    "PICKUP_REGION_M",
    "PaperState",
    "STAMP_CODES",
    "TARGET_EXTENT_M",
    "TARGET_SIZE_M",
    "Task",
    "_clip_ink",
    "evaluate_stamp",
    "evidence",
    "ink_command",
    "ink_coverage",
    "ink_pattern",
    "print_frame",
    "relative",
    "rotate",
    "sample_document",
    "stamp_bundle",
    "stamp_metadata",
    "wrap",
]

# One source-derived print frame for contact evidence and the deposited ink quad.


def print_frame(info):
    """Minimum-area rectangle enclosing the source print outline; metres in stamp space."""
    return _print.print_frame(_facade, info)


@lru_cache(maxsize=8)
def _print_frame(points, z):
    return _print.compute_print_frame(_facade, points, z)


def ink_command(ink, paper_id="carrier0", part_id="moving/ink_mark"):
    """Freeze the actual print on its sheet, including clipped UVs and a second mark slot."""
    return _print.ink_command(_facade, ink, paper_id, part_id)


@lru_cache(maxsize=4)
def ink_pattern(bundle):
    """Normalized UV samples and opacity-area weights from the authored ink texture."""
    return _print.ink_pattern(bundle)


def ink_coverage(corners, target, pattern):
    """Opacity-weighted visible ink area, before clipping, in the paper coordinate frame."""
    return _print.ink_coverage(_facade, corners, target, pattern)


def _clip_ink(corners):
    """Clip a print quad to the sheet, carrying UVs; pad its <=8 vertices for a fixed fan."""
    return _print.clip_ink(_facade, corners)


def rotate(r, p):
    return _print.rotate(r, p)


def relative(r, p):
    return _print.relative(r, p)


def wrap(a):
    return _print.wrap(_facade, a)


def _stamp_world_geometry(item, info):
    return _print.stamp_world_geometry(_facade, item, info)


def evidence(state, info, target, paper_id="carrier0", *, stamp_geometry=None):
    return _print.evidence(_facade, state, info, target, paper_id, stamp_geometry=stamp_geometry)


# W-U08: stamp the two blank sheets in a finite five-sheet stream.


STAMP_CODES = {"S02", "S04", "S05"}
DOCUMENTS = ("incoming", "process", "outgoing")
TARGET_SIZE_M = (0.056, 0.056)
PAPER_HALF_M = (0.105, 0.074)
EDGE_M = 0.005
TARGET_EXTENT_M = tuple(PAPER_HALF_M[i] - TARGET_SIZE_M[i] / 2 - EDGE_M for i in (0, 1))
PICKUP_REGION_M = (-0.30, -0.08, -0.30, 0.30)


def sample_document(rng, pickup_region=PICKUP_REGION_M, target_extent=TARGET_EXTENT_M):
    return _layout.sample_document(_facade, rng, pickup_region, target_extent)


def _distractor_pose(geometry, rng):
    return _layout.distractor_pose(_facade, geometry, rng)


def stamp_bundle(code):
    return _layout.stamp_bundle(_facade, code)


@lru_cache(maxsize=5)
def stamp_metadata(code):
    return _layout.stamp_metadata(_facade, code)


@dataclass
class PaperState:
    target: dict
    document: dict
    prestamped: bool
    imprint: bool = False
    pending_failure: dict | None = None
    maximum_imprint_slip_m: float = 0.0
    ink: dict | None = None
    ink_sent: bool = False
    mark_count: int = 0
    press_armed: bool = True
    stamp_evidence: dict = field(default_factory=dict)
    since: dict = field(default_factory=dict)
    completed: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    outcome: TaskResult | None = None
    active_stamp_id: str | None = None


class Task(AssemblyTask):
    task_id = "W-U08"
    instruction = instruction_template("W-U08")
    subtask_weights = {"blank_paper_1": 45, "blank_paper_2": 45, "completion": 10}
    kind_choices: ClassVar[set[str]] = {"stamp"}
    document_pickup_limits = (-0.34, -0.10, -0.55, 0.55)
    config_fields = AssemblyTask.config_fields | {
        "stamp_variant",
        "press_dwell_s",
        "lift_clearance_m",
        "lift_dwell_s",
        "target_xy_extent_m",
        "pickup_region_xy_m",
        "max_ink_outside_fraction",
        "target_size_xy_m",
        "paper_asset",
        "paper_count",
        "prestamped_count",
        "paper_spacing_m",
        "first_paper_y_m",
        "expert_ready_y_m",
        "clutter_assets",
        "clutter_count",
    }

    @property
    def stamp_info(self):
        return stamp_metadata(self.config.stamp_variant)

    def paper_asset_bundle(self):
        return (asset_root().parent / self.config.paper_asset).parent

    def stamp_target(self, paper_id="carrier0"):
        return self.papers[paper_id].target

    def validate_config(self):
        super().validate_config()
        if self.config.stamp_variant not in STAMP_CODES:
            raise ValueError("Select a reviewed stamp")
        for key, lo, hi in [
            ("press_dwell_s", 0.2, 1),
            ("lift_clearance_m", 0.03, 0.1),
            ("lift_dwell_s", 0.1, 1),
            ("max_ink_outside_fraction", 0, 1),
        ]:
            try:
                as_float(self.config[key], key, min_value=lo, max_value=hi)
            except ValueError:
                raise ValueError("invalid stamp gate " + key) from None
        region = self.config.pickup_region_xy_m
        limits = self.document_pickup_limits
        if len(region) != 4 or not (
            limits[0] <= region[0] < region[1] <= limits[1]
            and limits[2] <= region[2] < region[3] <= limits[3]
        ):
            raise ValueError("stamp pickup region exceeds clear desk")
        try:
            extent = as_vec(tuple(self.config.target_xy_extent_m), 2, "target_xy_extent_m")
            for value, limit in zip(extent, (0.072, 0.041), strict=True):
                as_float(value, "target extent", min_value=0, max_value=limit + 1e-12)
        except (TypeError, ValueError):
            raise ValueError("invalid target range") from None
        if list(self.config.target_size_xy_m) != list(TARGET_SIZE_M):
            raise ValueError("W-U08 requires a 56mm square target")
        if self.config.paper_count != 5 or self.config.prestamped_count != 3:
            raise ValueError("W-U08 requires five sheets, three already stamped")
        if not 0.18 <= self.config.paper_spacing_m <= 0.25:
            raise ValueError("Paper spacing must prevent carrier overlap")

    def sample_episode(self, seed):
        return _layout.sample_episode(_facade, self, seed)

    def scene_spec(self):
        return _layout.scene_spec(_facade, __class__, self)

    def reset(self, context, rng):
        super().reset(context, rng)
        self._robot_contact_metadata = getattr(context, "robot_contact_metadata", None)
        self._substep_stamp_results = None
        for entity in self.definitions:
            if entity.entity_id.startswith("clutter"):
                context.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )
        self.papers = {
            name: PaperState(
                target=paper.target,
                document=paper.document,
                prestamped=paper.prestamped,
                mark_count=int(paper.prestamped),
            )
            for name, paper in self.papers.items()
        }
        self._static_paper_state = None
        self.preset_ink_sent = set()
        for name, paper in self.papers.items():
            if paper.prestamped:
                context.get(name).apply_visual(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)

    def expert_condition(self, name, state, context, condition):
        paper_id = condition.get("target_id", "carrier0")
        paper = self.papers[paper_id]
        if name == "paper_imprinted":
            return paper.imprint
        if name == "stamp_complete":
            return bool(paper.outcome and paper.outcome.status == TaskStatus.SUCCESS)
        if name == "stamp_aligned":
            region = paper.target
            d = evidence(state, self.stamp_info, region, paper_id)
            error = sqrt(
                sum((d["face_center_paper_m"][i] - region["xy_m"][i]) ** 2 for i in (0, 1))
            )
            return bool(
                state["entities"]["part0"].get("grasped")
                and error <= 0.0035
                and 0.004 <= d["face_height_m"] <= 0.014
                and d["tilt_rad"] <= pi / 60
                and d["yaw_error_rad"] <= pi / 60
                and d["footprint_inside_target"]
            )
        return super().expert_condition(name, state, context, condition)

    def _sample_clutter(self, seed):
        return _layout.sample_clutter(_facade, self, seed)

    def expert_targets(self, selector, state, completed, context):
        if selector == "blank_papers":
            blanks = [
                name for i, name in enumerate(self.papers) if not self.papers[name].prestamped
            ]
            ready = [
                name
                for name in blanks
                if state["entities"][name]["position"][1] >= self.config.expert_ready_y_m
            ]
            return [dict(key=name, target_id=name) for name in ready], len(ready) == len(blanks)
        return super().expert_targets(selector, state, completed, context)

    def preset_ink(self, name):
        cx, cy = self.papers[name].target["xy_m"]
        hx, hy = [s / 2 for s in print_frame(self.stamp_info)["size_xy_m"]]
        return dict(
            center_xy_m=[cx, cy],
            yaw_rad=0.0,
            footprint_paper_xy_m=[
                [cx + x, cy + y] for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
            ],
        )

    def update(self, state, dt):
        commands = list(AssemblyTask.update(self, state, dt))
        for i, name in enumerate(self.papers):
            attempt = self.papers[name]
            if self.papers[name].prestamped and name not in self.preset_ink_sent:
                commands.append(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)
            if attempt.ink and not attempt.ink_sent:
                part = "moving/ink_mark" if attempt.mark_count == 1 else "moving/ink_repeat"
                commands.append(ink_command(attempt.ink, name, part))
                attempt.ink_sent = True
        return tuple(commands)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.outcome:
            return
        previous = self._substep_stamp_results
        if previous is not None and (
            previous[0] or previous[1] == self.config.paper_count - self.config.prestamped_count
        ):
            return
        stamp = scene.get("part0")
        offset = scene.loader.offset
        robot = self._robot_contact_metadata
        entities = {}
        paths = {}
        for name in ("part0", *self.papers):
            obj = scene.get(name)
            position, _, rotation, velocity, angular_velocity = obj.read_substep_kinematics(dt)
            entities[name] = dict(
                position=tuple(p - delta for p, delta in zip(position, offset, strict=True)),
                rotation=rotation,
                velocity=velocity,
                angular_velocity=angular_velocity,
            )
            paths[name] = scene.entity_specs[name].prim_path + (
                "/moving" if name in self.papers else ""
            )
        entities["part0"].update(
            grasped=is_contact_grasped(stamp.read_substep_contact_force(robot)),
            support_contact_n={
                name: stamp.read_substep_support_contact(name, robot) for name in self.papers
            },
        )
        state = dict(
            sim_time_s=sim_time_s,
            entities=entities,
            assembly=dict(paths=paths),
            contact_pairs=scene.contact_pairs.get_pairs(),
        )
        self._substep_stamp_results = self._advance_stamps(state)

    def _advance_stamps(self, state):
        failures, successes = [], 0
        stamp_info = self.stamp_info
        stamp_geometry = _stamp_world_geometry(state["entities"]["part0"], stamp_info)
        for name, attempt in self.papers.items():
            result = evaluate_stamp(
                attempt,
                state,
                self.config,
                stamp_info,
                self.papers[name].target,
                name,
                pattern=self.ink_pattern,
                required=not attempt.prestamped,
                stamp_geometry=stamp_geometry,
            )
            if result.status == TaskStatus.FAILURE:
                failures.append((name, result))
            if not attempt.prestamped:
                successes += result.status == TaskStatus.SUCCESS
        return failures, successes

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        results = getattr(self, "_substep_stamp_results", None)
        if results is None:
            results = self._advance_stamps(state)
        failures, successes = results
        metrics = {}
        if failures:
            name, result = failures[0]
            status, reason = TaskStatus.FAILURE, result.reason
            metrics["paper_index"] = int(name[7:])
        elif successes == self.config.paper_count - self.config.prestamped_count:
            status, reason = TaskStatus.SUCCESS, "all_blank_papers_stamped_and_lifted"
        else:
            status, reason = TaskStatus.RUNNING, ""
        # Number the two blank papers in scene order, independent of stamping order.
        checks = {"completion": status == TaskStatus.SUCCESS}
        for i, (name, attempt) in enumerate(
            ((name, attempt) for name, attempt in self.papers.items() if not attempt.prestamped), 1
        ):
            checks[f"blank_paper_{i}"] = "lift" in attempt.completed
            metrics[f"blank_{i}_paper_index"] = int(name[7:])
        score, breakdown = weighted_score(status, self.subtask_weights, checks)
        result = TaskResult(status, reason, {**metrics, **breakdown}, score=score)
        if status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def video_labels(self, state):
        papers = state["operation"]["papers"]
        done = sum(p["complete"] for p in papers.values())
        inks = [p["ink"] for p in papers.values() if p["ink"]]
        latest = max(inks, key=lambda x: x["time_s"]) if inks else None
        fraction = f"{latest['outside_fraction']:.1%}" if latest else "--"
        reason = (
            self.outcome.reason
            if self.outcome and self.outcome.status == TaskStatus.FAILURE
            else "Duplicate, >10% outside, or missed blank: failure"
        )
        return (
            f"Stamp only blank papers | t={state['sim_time_s']:.2f}s",
            f"5 sheets | 3 already stamped | blank sheets completed {done}/2",
            f"Latest ink outside: {fraction} | limit 10% | press 0.25s then lift",
            reason,
        )

    def expert_step(self, step, state):
        region = self.stamp_target(step.get("target_id", "carrier0"))
        if step.get("skill") in {"move_object", "seat"}:
            yaw = region["yaw_rad"]
            paper_r = state["entities"][step.get("target_id", "carrier0")]["rotation"]
            yaw += atan2(paper_r[1][0], paper_r[0][0]) - print_frame(self.stamp_info)["yaw_rad"]
            step = dict(step, yaw_rad=yaw)
        if step.get("target_query") == "paper_lift":
            step["orientation_wxyz"] = tuple(state["entities"]["part0"]["orientation_wxyz"])
        return step

    def expert_target(self, name, state, context, step):
        if name.startswith("paper_"):
            paper_id = step.get("target_id", "carrier0")
            region = self.stamp_target(paper_id)
            paper = state["entities"][paper_id]
            item = state["entities"]["part0"]
            if name == "paper_lift":
                anchor = context.setdefault("stamp_lift_anchors", {}).setdefault(
                    paper_id, tuple(item["position"][:2])
                )
                fc = print_frame(self.stamp_info)["center_m"]
                face_z = rotate(item["rotation"], fc)[2]
                return [*anchor, paper["position"][2] + 0.005 + 0.07 - face_z]
            heights = {"paper_approach": 0.09, "paper_align": 0.008, "paper_press": -0.0006}
            local = [*region["xy_m"], 0.005 + heights[name]]
            offset = rotate(paper["rotation"], local)
            fc = self.stamp_info["face_center_m"]
            yaw = region["yaw_rad"]
            frame = print_frame(self.stamp_info)
            fc = frame["center_m"]
            yaw += atan2(paper["rotation"][1][0], paper["rotation"][0][0]) - frame["yaw_rad"]
            fc = [cos(yaw) * fc[0] - sin(yaw) * fc[1], sin(yaw) * fc[0] + cos(yaw) * fc[1], fc[2]]
            target = [
                paper["position"][i] + offset[i] - fc[i] + step.get("offset_m", [0, 0, 0])[i]
                for i in range(3)
            ]
            if name in {"paper_align", "paper_press"}:
                for i in (0, 1):
                    error = target[i] - item["position"][i]
                    target[i] += max(-0.008, min(0.008, 0.75 * error))
            return target
        return super().expert_target(name, state, context, step)

    def state_fields(self):
        static_papers = getattr(self, "_static_paper_state", None)
        if static_papers is None or set(static_papers) != set(self.papers):
            static_papers = {
                name: (copy_state_fields(p.target), copy_state_fields(p.document))
                for name, p in self.papers.items()
            }
            self._static_paper_state = static_papers
        papers_out = {}
        for name, p in self.papers.items():
            target_cp, doc_cp = static_papers[name]
            ev = p.stamp_evidence
            if ev:
                ev_cp = {
                    **ev,
                    "face_center_paper_m": list(ev["face_center_paper_m"]),
                    "footprint_paper_xy_m": [list(pt) for pt in ev["footprint_paper_xy_m"]],
                    "print_contact_colliders": list(ev["print_contact_colliders"]),
                }
            else:
                ev_cp = {}
            papers_out[name] = dict(
                target=target_cp,
                document=doc_cp,
                prestamped=p.prestamped,
                imprint=p.imprint,
                ink=p.ink,
                mark_count=p.mark_count,
                complete=bool(p.outcome and p.outcome.status == TaskStatus.SUCCESS),
                evidence=ev_cp,
            )
        result = super().state_fields()
        result["operation"] = dict(kind="stamp", papers=papers_out)
        return result

    def subtask_progress(self, state, result):
        if not getattr(self, "dual_stamps", False):
            return None
        papers = {name: p for name, p in self.papers.items() if not p.prestamped}
        if not papers:
            return {}
        imprint_weight, remainder = divmod(54, len(papers))
        lift_weight, lift_remainder = divmod(36, len(papers))
        stages = {}
        for i, (name, attempt) in enumerate(papers.items()):
            stages[f"{name}_imprinted"] = (
                imprint_weight + int(i < remainder),
                attempt.imprint,
            )
            stages[f"{name}_lifted"] = (
                lift_weight + int(i < lift_remainder),
                "lift" in attempt.completed,
            )
        return stages


class DualStampTask(Task):
    task_id = "W-U08-DUAL"
    config_fields = Task.config_fields | {"dual_stamps"}

    # The same instruction is supplied by the dual task's language resource.
    instruction = "Stamp each unstamped sheet inside its marked box."

    @property
    def dual_stamps(self):
        return getattr(self.config, "dual_stamps", False)

    @property
    def stamp_ids(self):
        return ("part0", "part1") if self.dual_stamps else ("part0",)

    def sample_episode(self, seed):
        return _layout.dual_sample_episode(_facade, self, seed)

    def scene_spec(self):
        return _layout.dual_scene_spec(_facade, self)

    def reset(self, context, rng):
        AssemblyTask.reset(self, context, rng)
        self._robot_contact_metadata = getattr(context, "robot_contact_metadata", None)
        self._substep_stamp_results = None
        self.unassigned_press_since = {}
        self.simultaneous_press_since = None
        self.simultaneous_press_s = 0.0
        for entity in self.definitions:
            if entity.entity_id.startswith("clutter"):
                context.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )
        self.papers = {
            name: PaperState(
                target=paper.target,
                document=paper.document,
                prestamped=paper.prestamped,
                mark_count=int(paper.prestamped),
            )
            for name, paper in self.papers.items()
        }
        self._static_paper_state = None
        self.preset_ink_sent = set()
        for name, paper in self.papers.items():
            if paper.prestamped:
                context.get(name).apply_visual(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)

    def _is_stamp_aligned(self, state, paper_id, *, pos_tol_m=0.0035):
        paper = self.papers[paper_id]
        region = paper.target
        stamp_id = self.stamp_assignments.get(paper_id, "part0")
        d = _dual_stamp_evidence(state, self.stamp_info, region, paper_id, stamp_id=stamp_id)
        error = sqrt(sum((d["face_center_paper_m"][i] - region["xy_m"][i]) ** 2 for i in (0, 1)))
        return bool(
            state["entities"][stamp_id].get("grasped")
            and error <= pos_tol_m
            and 0.004 <= d["face_height_m"] <= 0.014
            and d["tilt_rad"] <= pi / 60
            and d["yaw_error_rad"] <= pi / 60
            and d["footprint_inside_target"]
        )

    def expert_condition(self, name, state, context, condition):
        if name == "both_papers_imprinted":
            return (
                all(self.papers[paper].imprint for paper in self.stamp_assignments)
                and self.simultaneous_press_s >= 0.20
            )
        if name == "both_stamps_aligned":
            return all(
                self._is_stamp_aligned(state, paper, pos_tol_m=0.0065)
                for paper in self.stamp_assignments
            )
        paper_id = condition.get("target_id", "carrier0")
        if name == "paper_ready":
            if self.dual_stamps and len(self.stamp_assignments) == 2:
                left_p, right_p = tuple(self.stamp_assignments.keys())
                y_l = float(state["entities"][left_p]["position"][1])
                y_r = float(state["entities"][right_p]["position"][1])
                gap = y_l - y_r
                return y_r >= min(-0.35, 0.44 - gap)
            min_y = condition.get("min_y_m")
            if min_y is None:
                return True
            return state["entities"][paper_id]["position"][1] >= float(min_y)
        paper = self.papers[paper_id]
        if name == "paper_imprinted":
            return paper.imprint
        if name == "stamp_complete":
            return bool(paper.outcome and paper.outcome.status == TaskStatus.SUCCESS)
        if name == "stamp_aligned":
            return self._is_stamp_aligned(state, paper_id, pos_tol_m=0.0035)
        return AssemblyTask.expert_condition(self, name, state, context, condition)

    def _sample_clutter(self, seed):
        return _layout.dual_sample_clutter(_facade, self, seed)

    def expert_targets(self, selector, state, completed, context):
        if selector == "dual_paper_pair":
            left, right = self.stamp_assignments
            return [{"key": "pair", "left_paper": left, "right_paper": right}], True
        if selector == "blank_papers":
            blanks = [
                name for i, name in enumerate(self.papers) if not self.papers[name].prestamped
            ]
            ready = [
                name
                for name in blanks
                if state["entities"][name]["position"][1] >= self.config.expert_ready_y_m
            ]
            return [dict(key=name, target_id=name) for name in ready], len(ready) == len(blanks)
        return AssemblyTask.expert_targets(self, selector, state, completed, context)

    def update(self, state, dt):
        commands = list(AssemblyTask.update(self, state, dt))
        for i, name in enumerate(self.papers):
            attempt = self.papers[name]
            if self.papers[name].prestamped and name not in self.preset_ink_sent:
                commands.append(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)
            if attempt.ink and not attempt.ink_sent:
                part = "moving/ink_mark" if attempt.mark_count == 1 else "moving/ink_repeat"
                commands.append(ink_command(attempt.ink, name, part))
                attempt.ink_sent = True
        return tuple(commands)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.outcome:
            return
        previous = getattr(self, "_substep_stamp_results", None)
        if previous is not None and (
            previous[0]
            or previous[2] is not None
            or previous[1] == self.config.paper_count - self.config.prestamped_count
        ):
            return
        offset = scene.loader.offset
        robot = getattr(self, "_robot_contact_metadata", None)
        entities = {}
        paths = {}
        for name in (*self.stamp_ids, *self.papers):
            obj = scene.get(name)
            position, _, rotation, velocity, angular_velocity = obj.read_substep_kinematics(dt)
            entities[name] = dict(
                position=tuple(p - delta for p, delta in zip(position, offset, strict=True)),
                rotation=rotation,
                velocity=velocity,
                angular_velocity=angular_velocity,
            )
            paths[name] = scene.entity_specs[name].prim_path + (
                "/moving" if name in self.papers else ""
            )
        for stamp_id in self.stamp_ids:
            stamp = scene.get(stamp_id)
            entities[stamp_id].update(
                grasped=is_contact_grasped(stamp.read_substep_contact_force(robot)),
                support_contact_n={
                    name: stamp.read_substep_support_contact(name, robot) for name in self.papers
                },
            )
        state = dict(
            sim_time_s=sim_time_s,
            entities=entities,
            assembly=dict(paths=paths),
            contact_pairs=scene.contact_pairs.get_pairs(),
        )
        self._substep_stamp_results = self._advance_stamps(state)

    def _select_active_stamp(self, state, paper_id, attempt):
        return _scoring.dual_select_active_stamp(_facade, self, state, paper_id, attempt)

    def _advance_stamps(self, state):
        return _scoring.dual_advance_stamps(_facade, self, state)

    @measured_progress
    def evaluate(self, state):
        return _scoring.dual_evaluate(_facade, self, state)

    def _track_dual_contacts(self, state, info, geometry):
        return _scoring.dual_track_dual_contacts(_facade, self, state, info, geometry)

    def expert_step(self, step, state):
        paper_id = step.get("target_id", "carrier0")
        region = self.stamp_target(paper_id)
        if step.get("skill") in {"move_object", "seat"}:
            yaw = region["yaw_rad"]
            paper = state["entities"][paper_id]
            paper_r = paper["rotation"]
            yaw += atan2(paper_r[1][0], paper_r[0][0]) - print_frame(self.stamp_info)["yaw_rad"]
            step = dict(step, yaw_rad=yaw)
            if (
                self.dual_stamps
                and step.get("target_query") == "paper_approach"
                and step.get("robot_id") == "left"
                and paper["position"][1] < -0.30
            ):
                # The downstream arm stages over the near edge for far
                # upstream targets. Alignment then follows the paper itself.
                step["offset_m"] = [-0.060, 0.015, 0.0]
        if step.get("target_query") == "paper_lift":
            step["orientation_wxyz"] = tuple(
                state["entities"][step["object_id"]]["orientation_wxyz"]
            )
        return step

    def expert_target(self, name, state, context, step):
        if name.startswith("paper_"):
            paper_id = step.get("target_id", "carrier0")
            region = self.stamp_target(paper_id)
            paper = state["entities"][paper_id]
            item = state["entities"][step["object_id"]]
            if name == "paper_lift":
                anchor = context.setdefault("stamp_lift_anchors", {}).setdefault(
                    paper_id, tuple(item["position"][:2])
                )
                fc = print_frame(self.stamp_info)["center_m"]
                face_z = rotate(item["rotation"], fc)[2]
                return [*anchor, paper["position"][2] + 0.005 + 0.07 - face_z]
            heights = {"paper_approach": 0.09, "paper_align": 0.008, "paper_press": -0.0006}
            local = [*region["xy_m"], 0.005 + heights[name]]
            offset = rotate(paper["rotation"], local)
            fc = self.stamp_info["face_center_m"]
            yaw = region["yaw_rad"]
            frame = print_frame(self.stamp_info)
            fc = frame["center_m"]
            yaw += atan2(paper["rotation"][1][0], paper["rotation"][0][0]) - frame["yaw_rad"]
            fc = [cos(yaw) * fc[0] - sin(yaw) * fc[1], sin(yaw) * fc[0] + cos(yaw) * fc[1], fc[2]]
            target = [
                paper["position"][i] + offset[i] - fc[i] + step.get("offset_m", [0, 0, 0])[i]
                for i in range(3)
            ]
            if name in {"paper_align", "paper_press"}:
                for i in (0, 1):
                    error = target[i] - item["position"][i]
                    target[i] += max(-0.008, min(0.008, 0.75 * error))
            return target
        return AssemblyTask.expert_target(self, name, state, context, step)

    def state_fields(self):
        def _copy_flat_map(m):
            return {k: list(v) if isinstance(v, list) else v for k, v in m.items()}

        def _copy_evidence(ev):
            if not ev:
                return dict(ev)
            out = dict(ev)
            if "face_center_paper_m" in out:
                out["face_center_paper_m"] = list(out["face_center_paper_m"])
            if "footprint_paper_xy_m" in out:
                out["footprint_paper_xy_m"] = [list(pt) for pt in out["footprint_paper_xy_m"]]
            if "print_contact_colliders" in out:
                out["print_contact_colliders"] = list(out["print_contact_colliders"])
            pf = out.get("print_frame_local")
            if isinstance(pf, dict):
                pf_copy = dict(pf)
                if "center_m" in pf_copy:
                    pf_copy["center_m"] = list(pf_copy["center_m"])
                if "size_xy_m" in pf_copy:
                    pf_copy["size_xy_m"] = list(pf_copy["size_xy_m"])
                if "corners_m" in pf_copy:
                    pf_copy["corners_m"] = [list(c) for c in pf_copy["corners_m"]]
                out["print_frame_local"] = pf_copy
            return out

        static_papers = getattr(self, "_static_paper_state", None)
        if static_papers is None or set(static_papers) != set(self.papers):
            static_papers = {
                name: (_copy_flat_map(p.target), _copy_flat_map(p.document))
                for name, p in self.papers.items()
            }
            self._static_paper_state = static_papers
        result = dict(
            assembly=dict(
                kind=self.config.assembly_kind,
                slots=[_copy_flat_map(s) for s in self.slots],
                goals=list(self.goals),
                items=list(self.items),
                paths=dict(self.paths),
                robot_path=self.robot_path,
            ),
            assembly_progress=dict(
                current=dict(self.current),
                completed=dict(self.completed),
                accepted=dict(self.accepted),
            ),
            operation=dict(
                kind="stamp",
                papers={
                    name: dict(
                        target=static_papers[name][0],
                        document=static_papers[name][1],
                        prestamped=p.prestamped,
                        imprint=p.imprint,
                        ink=p.ink,
                        mark_count=p.mark_count,
                        complete=bool(p.outcome and p.outcome.status == TaskStatus.SUCCESS),
                        evidence=_copy_evidence(p.stamp_evidence),
                    )
                    for name, p in self.papers.items()
                },
            ),
        )
        if self.dual_stamps:
            result["operation"]["stamp_assignments"] = dict(self.stamp_assignments)
            result["operation"]["simultaneous_press_s"] = self.simultaneous_press_s
        return result


def evaluate_stamp(
    self,
    state,
    config,
    info,
    target,
    paper_id="carrier0",
    *,
    pattern,
    required=True,
    stamp_geometry=None,
):
    """One imprint per continuous press/lift cycle; grade visible ink, not angle or drift."""
    return _scoring.evaluate_stamp(
        _facade,
        self,
        state,
        config,
        info,
        target,
        paper_id,
        pattern=pattern,
        required=required,
        stamp_geometry=stamp_geometry,
    )


def _dual_stamp_evidence(
    state, info, target, paper_id="carrier0", *, stamp_geometry=None, stamp_id="part0"
):
    return _scoring.dual_stamp_evidence(
        _facade, state, info, target, paper_id, stamp_geometry=stamp_geometry, stamp_id=stamp_id
    )


def _evaluate_dual_stamp(
    self,
    state,
    config,
    info,
    target,
    paper_id="carrier0",
    *,
    pattern,
    required=True,
    stamp_geometry=None,
    stamp_id="part0",
):
    """One imprint per continuous press/lift cycle; grade visible ink, not angle or drift."""
    return _scoring.evaluate_dual_stamp(
        _facade,
        self,
        state,
        config,
        info,
        target,
        paper_id,
        pattern=pattern,
        required=required,
        stamp_geometry=stamp_geometry,
        stamp_id=stamp_id,
    )
