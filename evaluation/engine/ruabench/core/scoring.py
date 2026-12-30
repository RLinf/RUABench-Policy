"""Deterministic episode-local milestone dwell and violation settlement."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isclose
from types import MappingProxyType

from .config import as_bool, as_float


@dataclass(frozen=True)
class MilestoneSpec:
    """A milestone's credit and continuous dwell requirement.

    Revocable credit can be lost until global success. Global success latches
    every completed milestone, regardless of the declaration's latch flag.
    """

    name: str
    points: float
    dwell_s: float = 0.0
    revocable: bool = False
    latch_on_complete: bool = True

    def __post_init__(self):
        object.__setattr__(self, "points", as_float(self.points, "points", non_negative=True))
        object.__setattr__(self, "dwell_s", as_float(self.dwell_s, "dwell_s", non_negative=True))
        for key in ("revocable", "latch_on_complete"):
            object.__setattr__(self, key, as_bool(getattr(self, key), key))


@dataclass(frozen=True)
class ViolationSpec:
    name: str
    fatal: bool = True
    penalty: float = 0.0
    zero_score_on_fatal: bool = True

    def __post_init__(self):
        object.__setattr__(self, "penalty", as_float(self.penalty, "penalty", non_negative=True))
        for key in ("fatal", "zero_score_on_fatal"):
            object.__setattr__(self, key, as_bool(getattr(self, key), key))


@dataclass(frozen=True)
class ScoreSnapshot:
    score: float
    max_score: float
    completed: tuple[str, ...]
    active_dwell_s: Mapping[str, float]
    violations: tuple[str, ...]
    terminal: bool
    succeeded: bool


class ScoreTracker:
    """Accumulate continuous dwell and charge each observed violation once."""

    def __init__(
        self,
        milestones: Sequence[MilestoneSpec],
        violations: Sequence[ViolationSpec] = (),
        *,
        terminate_on_success: bool = True,
    ):
        self._milestones = tuple(milestones)
        self._violations = tuple(violations)
        for specs in (self._milestones, self._violations):
            names = set()
            for spec in specs:
                if not isinstance(spec.name, str) or not spec.name.strip():
                    raise ValueError("score spec names must be nonempty strings")
                if spec.name in names:
                    raise ValueError(f"duplicate score spec name: {spec.name!r}")
                names.add(spec.name)
        self._max_score = fsum(m.points for m in self._milestones)
        self._terminate_on_success = as_bool(terminate_on_success, "terminate_on_success")
        self._dwell = dict.fromkeys((m.name for m in self._milestones), 0.0)
        self._completed: set[str] = set()
        self._observed: set[str] = set()
        self.reset()

    def reset(self) -> None:
        self._completed.clear()
        self._observed.clear()
        for name in self._dwell:
            self._dwell[name] = 0.0
        self._snapshot = self._make_snapshot(terminal=False, succeeded=False, zero_score=False)

    def _make_snapshot(self, *, terminal, succeeded, zero_score):
        completed = tuple(m.name for m in self._milestones if m.name in self._completed)
        observed = tuple(v.name for v in self._violations if v.name in self._observed)
        earned = fsum(m.points for m in self._milestones if m.name in self._completed)
        penalty = fsum(v.penalty for v in self._violations if v.name in self._observed)
        return ScoreSnapshot(
            0.0 if zero_score else max(0.0, earned - penalty),
            self._max_score,
            completed,
            MappingProxyType(self._dwell.copy()),
            observed,
            terminal,
            succeeded,
        )

    def update(
        self,
        dt: float,
        conditions: Mapping[str, bool],
        violations: Mapping[str, bool] | None = None,
    ) -> ScoreSnapshot:
        if self._snapshot.terminal:
            return self._snapshot

        dt = as_float(dt, "dt", non_negative=True)
        fatal = zero_score = False
        if violations is not None:
            for spec in self._violations:
                if violations.get(spec.name, False):
                    self._observed.add(spec.name)
                    if spec.fatal:
                        fatal = True
                        zero_score |= spec.zero_score_on_fatal
        if fatal:
            self._snapshot = self._make_snapshot(
                terminal=True, succeeded=False, zero_score=zero_score
            )
            return self._snapshot

        for m in self._milestones:
            if not conditions.get(m.name, False):
                self._dwell[m.name] = 0.0
                if m.revocable and not self._snapshot.succeeded:
                    self._completed.discard(m.name)
            elif m.name not in self._completed:
                dwell = self._dwell[m.name] + dt
                self._dwell[m.name] = dwell
                if dwell >= m.dwell_s or isclose(dwell, m.dwell_s, rel_tol=1e-12):
                    self._completed.add(m.name)

        succeeded = bool(self._milestones) and len(self._completed) == len(self._milestones)
        self._snapshot = self._make_snapshot(
            terminal=succeeded and self._terminate_on_success,
            succeeded=succeeded,
            zero_score=False,
        )
        return self._snapshot

    def state_fields(self) -> dict:
        """Export the current snapshot as detached, JSON-compatible state fields."""
        s = self._snapshot
        return {
            "score": s.score,
            "max_score": s.max_score,
            "completed": list(s.completed),
            "active_dwell_s": dict(s.active_dwell_s),
            "violations": list(s.violations),
            "terminal": s.terminal,
            "succeeded": s.succeeded,
        }
