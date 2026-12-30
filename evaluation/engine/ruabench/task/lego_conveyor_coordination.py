"""Coordinate shared placement without serializing the conveyor pickup lanes."""

from __future__ import annotations

from dataclasses import dataclass, field

SIDES = {"left": -1, "right": 1}


def first_eligible_brick(
    state, candidates, assigned, window, last_station_y, belt_speed_m_s, x_range=None
):
    """Select a compatible moving brick with enough lead for approach and descent."""
    leading = min(window[1], last_station_y - belt_speed_m_s * 3.0)
    available = []
    for name in candidates:
        if name in assigned:
            continue
        part = state["entities"][name]
        x_m, y_m, _ = part["position"]
        if (
            window[0] <= y_m <= leading
            and (x_range is None or x_range[0] <= x_m <= x_range[1])
            and not part.get("grasped")
            and part["velocity"][1] > 0.005
            and part.get("support_contact_n", {}).get("feed", 0.0) > 0.001
        ):
            available.append((y_m, name))
    return max(available)[1] if available else None


@dataclass
class PyramidCenter:
    """Reserve the center from placement entry through the measured retreat."""

    next_order: int = 0
    owner: str | None = None
    intervals: list = field(default_factory=list)
    layers: tuple = ()
    active_order: int | None = None
    completed: set = field(default_factory=set)

    def order_ready(self, order):
        if not self.layers:
            return order == self.next_order
        if order in self.completed or self.next_order >= len(self.layers):
            return False
        return self.layers[order] == self.layers[self.next_order]

    @staticmethod
    def outside_center(arm, y_m):
        return SIDES[arm] * y_m >= 0.16

    def acquire(self, arm, order, state, peer_pick_station):
        if self.owner == arm:
            return order == self.active_order
        if self.owner is not None or not self.order_ready(order):
            return False
        peer = "right" if arm == "left" else "left"
        hand_y = state["robots"][peer]["hand_position"][1]
        if not self.outside_center(peer, hand_y):
            return False
        if peer_pick_station is not None and not self.outside_center(peer, peer_pick_station):
            return False
        self.owner = arm
        self.active_order = order
        self.intervals.append({"arm": arm, "order": order, "enter_s": state["sim_time_s"]})
        return True

    def release(self, arm, order, state):
        if order < self.next_order or order in self.completed:
            return True
        if order != self.active_order or self.owner != arm:
            return False
        hand_y = state["robots"][arm]["hand_position"][1]
        if not self.outside_center(arm, hand_y):
            return False
        self.intervals[-1]["exit_s"] = state["sim_time_s"]
        self.owner = None
        self.active_order = None
        self.completed.add(order)
        while self.next_order in self.completed:
            self.next_order += 1
        return True

    def intercept_allowed(self, arm, station_y):
        return self.owner in (None, arm) or self.outside_center(arm, station_y)
