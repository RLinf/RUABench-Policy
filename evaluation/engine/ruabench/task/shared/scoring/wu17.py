"""Episode scoring and trusted native progress for W-U17."""

from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from ruabench.task.shared.rules import RuleInstance

PROHIBITED_BYPASSES = frozenset(
    {
        "direct_state_injection",
        "teleport_bypass",
        "physics_disabled_bypass",
        "target_identity_substitution",
        "sensor_forgery",
        "episode_history_erasure",
    }
)


def _force(value):
    return (
        (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
        )
        and isfinite(value)
        and value >= 0
    )


def collect_native_progress(task, state, *, initial_support_planes_m=None):
    """Trusted evaluator hook, not a policy-supplied facts interface.

    For the page's 'pick up' milestone, measured bilateral engagement and
    separation from every declared support are required. If a trusted original
    support plane is supplied, the world-space lowest point must also clear it.
    Without that metadata this certifies grip/support separation, not lift
    height or a stable transported grasp. No invented clearance threshold.
    """
    if task.task_id != "W-U17":
        raise ValueError("This reader is for W-U17 only")
    now = state.get("sim_time_s")
    if not _force(now):
        raise ValueError("Native snapshot needs finite nonnegative sim_time_s")
    pairs = RuleInstance.solve(task.instance)
    target_carriers = {task.carriers[j].entity_id for _, j in pairs}
    target_rods = {f"part{i}" for i, _ in pairs}
    definitions = {entity.entity_id: entity for entity in task.definitions}
    missing, grip_evidence, grasped = [], {}, []
    entities = state.get("entities", {})
    planes = initial_support_planes_m or {}
    for name in sorted(target_rods):
        row = entities.get(name, {})
        contact = row.get("contact_force_n") or {}
        declared = definitions[name].parameters.get("support_contacts", ())
        support = row.get("support_contact_n")
        observed = (
            bool(declared)
            and isinstance(support, dict)
            and all(name in support and _force(support[name]) for name in declared)
        )
        bilateral = (
            row.get("grasped") is True
            and row.get("grasped_source") == "bilateral_contact"
            and all(
                _force(contact.get(side)) and contact[side] > 0.1
                for side in ("left_finger_n", "right_finger_n")
            )
        )
        separated = observed and all(support[name] <= 0.01 for name in declared)
        height_passed = True
        plane = planes.get(name)
        lowest = None
        if plane is not None:
            if (
                not isinstance(plane, (int, float, np.integer, np.floating))
                or isinstance(plane, (bool, np.bool_))
            ) or not isfinite(plane):
                raise ValueError("Trusted support planes must be finite world-z values")
            try:
                position, extents = row["position"], row["extents"]
                assert isfinite(position[2]) and isfinite(extents[2]) and extents[2] >= 0
                lowest = position[2] - extents[2]
                height_passed = lowest > plane
            except (KeyError, TypeError, IndexError, AssertionError):
                missing.append(name + ":world_lowest_point")
                height_passed = False
        if not observed:
            missing.append(name + ":declared_support_force_observations")
        if not all(side in contact for side in ("left_finger_n", "right_finger_n")):
            missing.append(name + ":bilateral_finger_forces")
        if bilateral and separated and height_passed:
            grasped.append(name)
        grip_evidence[name] = {
            "bilateral_native_engagement": bilateral,
            "declared_supports": list(declared),
            "support_forces_observed": observed,
            "separated_from_declared_supports": separated,
            "height_check": "trusted_support_plane"
            if plane is not None
            else "unavailable_support_separation_only",
            "support_plane_world_z_m": plane,
            "observed_lowest_world_z_m": lowest,
        }
    stable, qualification = [], {}
    for i, j in pairs:
        key = f"part{i}_slot{j}"
        try:
            # Original seated checks identity/length, current lid clearance,
            # envelope, support/contact, release and moving-carrier kinematics.
            current = bool(task.seated(state, f"part{i}", j))
        except (KeyError, TypeError, IndexError):
            current = False
            missing.append(key + ":complete_native_seated_snapshot")
        since = task.since.get(key)
        timed = (
            since is not None
            and _force(since)
            and since <= now
            and now - since >= task.config.required_dwell_s - 1e-8
        )
        completed = key in task.completed
        good = current and timed and completed
        if good:
            stable.append(key)
        qualification[key] = {
            "current_native_seated": current,
            "native_since_s": since,
            "native_completed": completed,
            "required_dwell_s": task.config.required_dwell_s,
            "current_and_native_dwell_complete": good,
        }
    return {
        "target_carriers": sorted(target_carriers),
        "target_rods": sorted(target_rods),
        "revealed_target_carriers": sorted(target_carriers.intersection(task.revealed)),
        "grasped_and_support_separated_rods": grasped,
        "current_stable_pairs": stable,
        "native_grasp_evidence": grip_evidence,
        "native_stability_evidence": qualification,
        "missing_native_inputs": sorted(set(missing)),
        "sim_time_s": now,
    }


_progress_collector = collect_native_progress


def register_w_u17_progress_collector(collector):
    """Keep the original task's progress extension point available to the scorer."""
    global _progress_collector
    _progress_collector = collector


@dataclass(frozen=True)
class ViolationCertificate:
    """Evidence supplied by a trusted external guard; this is not a detector."""

    code: str
    source: str = ""
    evidence: str = ""
    confirmed: bool = False
    sim_time_s: float | None = None

    def validate(self):
        if self.code not in PROHIBITED_BYPASSES:
            raise ValueError("Ordinary failure reason is not a prohibited-bypass certificate")
        if not isinstance(self.confirmed, (bool, np.bool_)):
            raise ValueError("confirmed must be an explicit boolean")
        if self.confirmed and (not self.source.strip() or not self.evidence.strip()):
            raise ValueError("Confirmed violations need trusted source and concrete evidence")
        if self.sim_time_s is not None and (
            (
                not isinstance(self.sim_time_s, (int, float, np.integer, np.floating))
                or isinstance(self.sim_time_s, (bool, np.bool_))
            )
            or not isfinite(self.sim_time_s)
            or self.sim_time_s < 0
        ):
            raise ValueError("Violation time must be finite and nonnegative")


class WU17Scorer:
    """Create a new ledger per reset; only the trusted evaluator calls this."""

    def __init__(self, episode_id):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Nonempty episode identity required")
        self.episode_id = episode_id
        self.revealed, self.grasped, self.stable = set(), set(), set()
        self.violations = []
        self.pending = []
        self.last_progress = None
        self.sources = {}
        self.native_episode_seed = None
        self.terminal_status = None
        self.terminal_runtime_outcome = None
        self.terminal_native_reason = None

    def observe_native(self, task, state, *, episode_id, source, initial_support_planes_m=None):
        if episode_id != self.episode_id:
            raise ValueError("Episode changed: create a new scorer after reset")
        if self.terminal_status is not None or self.violations:
            raise ValueError("Episode already terminal; do not earn post-terminal progress")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Trusted native observation source required")
        seed = task.episode_seed
        if self.native_episode_seed is not None and seed != self.native_episode_seed:
            raise ValueError("Native task seed changed: create a new scorer after reset")
        self.native_episode_seed = seed
        progress = _progress_collector(
            task, state, initial_support_planes_m=initial_support_planes_m
        )
        for key, attribute, input_key in [
            ("r1", "revealed", "revealed_target_carriers"),
            ("r2", "grasped", "grasped_and_support_separated_rods"),
        ]:
            before = set(getattr(self, attribute))
            getattr(self, attribute).update(progress[input_key])
            if before != getattr(self, attribute):
                self.sources[key] = source
        current = set(progress["current_stable_pairs"])
        if current != self.stable:
            self.sources["r3"] = source
        self.stable = current  # Current validity revokes, then native dwell restores.
        self.last_progress = progress
        return progress

    def settle(
        self, native_status, *, reason="", runtime_outcome=None, infra_invalid=False, violations=()
    ):
        status = str(native_status).lower()
        if status not in {"running", "failure", "success"}:
            raise ValueError("Original native running/failure/success required")
        if self.terminal_status is not None and status != self.terminal_status:
            raise ValueError(
                "Native terminal result cannot be replaced; reset starts a new episode"
            )
        if not isinstance(infra_invalid, (bool, np.bool_)):
            raise ValueError("infra_invalid must be an explicit boolean")
        if runtime_outcome is not None and runtime_outcome != "timeout":
            raise ValueError(
                "Unsupported runtime_outcome; only an actual trusted slot timeout is mapped"
            )
        if self.terminal_status is not None:
            # Retain the first trusted runtime termination on repeated reads.
            # A retained expert can report native success before its slot ends;
            # record a subsequently observed actual timeout without changing100.
            if self.terminal_runtime_outcome is None and runtime_outcome == "timeout":
                self.terminal_runtime_outcome = "timeout"
            runtime_outcome = self.terminal_runtime_outcome
            reason = self.terminal_native_reason
        for event in violations:
            if not isinstance(event, ViolationCertificate):
                raise ValueError("Only explicit trusted ViolationCertificate is accepted")
            event.validate()
            rows = self.violations if event.confirmed else self.pending
            record = asdict(event)
            if record not in rows:
                rows.append(record)
        if self.terminal_status is None and (
            status in {"failure", "success"} or runtime_outcome == "timeout"
        ):
            self.terminal_status = status
            self.terminal_runtime_outcome = runtime_outcome
            self.terminal_native_reason = reason
        components = {
            "r1": 5 * len(self.revealed),
            "r2": 5 * len(self.grasped),
            "r3": 20 * len(self.stable),
            "finish": 0,
        }
        partial = sum(components.values())
        adjustment = 0
        if self.violations:
            outcome, score, adjustment = "FAIL", 0, -partial
        elif infra_invalid:
            outcome, score = "INFRA_INVALID", None
        elif status == "success":
            outcome, score = "SUCCESS", 100
            components["finish"] = 10
            adjustment = 100 - sum(components.values())
        else:
            outcome, score = (
                ("FAIL" if status == "failure" or runtime_outcome == "timeout" else "RUNNING"),
                partial,
            )
        return {
            "task_id": "W-U17",
            "episode_id": self.episode_id,
            "native_status": status,
            "native_reason": reason,
            "runtime_outcome": runtime_outcome,
            "outcome": outcome,
            "score": score,
            "earned_partial_score": partial,
            "components": components,
            "component_modes": {
                "r1": "historical",
                "r2": "historical",
                "r3": "current_reversible",
                "finish": "native_success_only",
            },
            "settlement_adjustment": adjustment,
            "evidence_sources": dict(self.sources),
            "confirmed_violations": [dict(row) for row in self.violations],
            "pending_unconfirmed_violations": [dict(row) for row in self.pending],
            "native_progress": self.last_progress,
            "live_anti_hacking_detector_installed": False,
            "violation_limit": "External trusted certificates only. Ordinary failure, unfamiliar legal strategy or missing expert milestones are not hacking.",
        }
