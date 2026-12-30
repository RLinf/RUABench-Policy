"""Deterministic, bounded 2D placement in meters with oriented footprints."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from math import cos, fsum, pi, sin

from .config import as_float, as_int, as_range, as_vec2
from .geom import obb_corners_2d, obb_overlaps_2d


@dataclass(frozen=True)
class Region2D:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self):
        for axis in ("x", "y"):
            lo_key, hi_key = f"{axis}_min", f"{axis}_max"
            lo, hi = as_range((getattr(self, lo_key), getattr(self, hi_key)), axis)
            object.__setattr__(self, lo_key, lo)
            object.__setattr__(self, hi_key, hi)

    def inset(self, margin) -> "Region2D":
        gap = as_float(margin, "margin", non_negative=True)
        return Region2D(self.x_min + gap, self.x_max - gap, self.y_min + gap, self.y_max - gap)

    def contains_points(self, pts) -> bool:
        for point in pts:
            x, y = as_vec2(point, "point")
            if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
                return False
        return True

    def sample_xy(self, rng) -> tuple[float, float]:
        return float(rng.uniform(self.x_min, self.x_max)), float(
            rng.uniform(self.y_min, self.y_max)
        )


@dataclass(frozen=True)
class Footprint:
    half_x: float
    half_y: float
    clearance: float = 0.0

    def __post_init__(self):
        for key in ("half_x", "half_y", "clearance"):
            object.__setattr__(self, key, as_float(getattr(self, key), key, non_negative=True))

    def corners(self, x, y, yaw):
        """World corners including this footprint's own clearance on each side."""
        return obb_corners_2d((x, y), self._padded_half, yaw)

    @property
    def _padded_half(self):
        return self.half_x + self.clearance, self.half_y + self.clearance


@dataclass(frozen=True)
class PlacedItem:
    name: str
    x: float
    y: float
    z: float
    yaw: float
    footprint: Footprint
    tag: str = "object"


@dataclass(frozen=True)
class PlacementSpec:
    name: str
    footprint: Footprint
    region: Region2D | None = None
    z: float = 0.0
    yaw_range: tuple[float, float] = (0.0, 0.0)
    clearance: float | None = None
    max_attempts: int = 200
    predicate: Callable[[PlacedItem], bool] | None = None
    tag: str = "object"


@dataclass(frozen=True)
class ClutterEntry:
    key: str
    footprint: Footprint
    weight: float = 1.0
    z: float = 0.0
    yaw_range: tuple[float, float] = (0.0, 2.0 * pi)


class _PlacementExhausted(ValueError):
    """A valid placement request exhausted its sampling budget."""


class LayoutManager:
    """Store placements in insertion order. The caller owns the RNG and its seed."""

    def __init__(self, rng, bounds: Region2D | None = None, *, default_clearance: float = 0.0):
        self.rng = rng
        self.bounds = bounds
        self.default_clearance = as_float(default_clearance, "default_clearance", non_negative=True)
        self._items: dict[str, PlacedItem] = {}
        self._gaps: dict[str, float] = {}

    @property
    def items(self) -> tuple[PlacedItem, ...]:
        return tuple(self._items.values())

    def get(self, name) -> PlacedItem:
        return self._items[name]

    def as_dict(self) -> dict:
        return {name: asdict(item) for name, item in self._items.items()}

    def _check_name(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("placement name must be a nonempty string")
        if name in self._items:
            raise ValueError(f"duplicate placement name: {name!r}")

    def reserve(self, name, x, y, footprint, *, z=0.0, yaw=0.0, tag="fixed") -> PlacedItem:
        """Register an existing obstacle, including fixtures outside the sampling bounds."""
        self._check_name(name)
        if not isinstance(footprint, Footprint):
            raise ValueError("footprint must be a Footprint")
        x, y = as_vec2((x, y), "center")
        item = PlacedItem(name, x, y, as_float(z, "z"), as_float(yaw, "yaw"), footprint, tag)
        self._items[name] = item
        self._gaps[name] = 0.0
        return item

    def overlaps(self, x, y, footprint, *, yaw=0.0, extra_clearance=0.0, ignore=()) -> bool:
        """Test XY intersection, honoring both footprints and either item's minimum gap."""
        xy = as_vec2((x, y), "center")
        yaw = as_float(yaw, "yaw")
        gap = as_float(extra_clearance, "extra_clearance", non_negative=True)
        skipped = frozenset(ignore)
        half = footprint._padded_half
        return any(
            obb_overlaps_2d(
                xy,
                half,
                yaw,
                (item.x, item.y),
                item.footprint._padded_half,
                item.yaw,
                clearance=max(gap, self._gaps[item.name]),
            )
            for item in self._items.values()
            if item.name not in skipped
        )

    def _sampling_region(self, region):
        if region is None:
            if self.bounds is None:
                raise ValueError("placement requires a finite region or LayoutManager bounds")
            return self.bounds
        if self.bounds is None:
            return region
        return Region2D(
            max(region.x_min, self.bounds.x_min),
            min(region.x_max, self.bounds.x_max),
            max(region.y_min, self.bounds.y_min),
            min(region.y_max, self.bounds.y_max),
        )

    def place(
        self,
        name,
        footprint,
        *,
        region=None,
        z=0.0,
        yaw_range=(0.0, 0.0),
        clearance=None,
        max_attempts=200,
        predicate=None,
        tag="object",
    ) -> PlacedItem:
        """Sample yaw, then a center that keeps the whole footprint in bounds."""
        self._check_name(name)
        if not isinstance(footprint, Footprint):
            raise ValueError("footprint must be a Footprint")
        region = self._sampling_region(region)
        z = as_float(z, "z")
        lo, hi = as_range(yaw_range, "yaw_range")
        gap = (
            self.default_clearance
            if clearance is None
            else as_float(clearance, "clearance", non_negative=True)
        )
        max_attempts = as_int(max_attempts, "max_attempts", positive=True)
        hx, hy = footprint._padded_half
        for _ in range(max_attempts):
            yaw = float(self.rng.uniform(lo, hi))
            c, s = abs(cos(yaw)), abs(sin(yaw))
            dx, dy = c * hx + s * hy, s * hx + c * hy
            xl, xh = region.x_min + dx, region.x_max - dx
            yl, yh = region.y_min + dy, region.y_max - dy
            if xl > xh or yl > yh:
                continue
            x, y = Region2D(xl, xh, yl, yh).sample_xy(self.rng)
            if self.overlaps(x, y, footprint, yaw=yaw, extra_clearance=gap):
                continue
            item = PlacedItem(name, x, y, z, yaw, footprint, tag)
            if predicate is not None and not predicate(item):
                continue
            self._items[name] = item
            self._gaps[name] = gap
            return item
        raise _PlacementExhausted(f"cannot place {name!r} after {max_attempts} attempts")

    def place_many(
        self, specs: Sequence[PlacementSpec], *, atomic: bool = True
    ) -> list[PlacedItem]:
        """Place in spec order. Atomic failure restores items, not the RNG stream."""
        added = []
        try:
            for spec in specs:
                added.append(
                    self.place(
                        spec.name,
                        spec.footprint,
                        region=spec.region,
                        z=spec.z,
                        yaw_range=spec.yaw_range,
                        clearance=spec.clearance,
                        max_attempts=spec.max_attempts,
                        predicate=spec.predicate,
                        tag=spec.tag,
                    )
                )
        except Exception:
            if atomic:
                for item in reversed(added):
                    del self._items[item.name]
                    del self._gaps[item.name]
            raise
        return added

    def scatter_clutter(
        self,
        pool: Sequence[ClutterEntry],
        count: int,
        *,
        region: Region2D | None = None,
        clearance: float | None = None,
        max_attempts: int = 200,
        predicate: Callable[[PlacedItem], bool] | None = None,
        name_prefix: str = "clutter",
        allow_fewer: bool = True,
    ) -> list[PlacedItem]:
        """Choose weighted distinct entries, trying other entries when one cannot fit."""
        count = as_int(count, "count", non_negative=True)
        if not count:
            return []
        max_attempts = as_int(max_attempts, "max_attempts", positive=True)
        choices = []
        for entry in pool:
            weight = as_float(entry.weight, f"{entry.key}.weight", non_negative=True)
            if weight:
                choices.append((entry, weight))
        if not allow_fewer and len(choices) < count:
            raise ValueError(f"not enough weighted clutter entries for {count} placements")

        added = []
        ordinal = 0
        while choices and len(added) < count:
            # Scale first so the sum remains finite even for large valid weights.
            scale = max(weight for _, weight in choices)
            draw = self.rng.uniform(0.0, fsum(weight / scale for _, weight in choices))
            index = len(choices) - 1
            for i, (_, weight) in enumerate(choices):
                draw -= weight / scale
                if draw < 0.0:
                    index = i
                    break
            entry, _ = choices.pop(index)
            while f"{name_prefix}_{ordinal}" in self._items:
                ordinal += 1
            try:
                item = self.place(
                    f"{name_prefix}_{ordinal}",
                    entry.footprint,
                    region=region,
                    z=entry.z,
                    yaw_range=entry.yaw_range,
                    clearance=clearance,
                    max_attempts=max_attempts,
                    predicate=predicate,
                    tag=entry.key,
                )
            except _PlacementExhausted:
                continue
            added.append(item)
        if not allow_fewer and len(added) != count:
            raise _PlacementExhausted(f"could place only {len(added)} of {count} clutter items")
        return added
