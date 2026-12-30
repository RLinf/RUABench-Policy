"""Pour-over prop landmarks and measured item poses."""

import json
from functools import lru_cache
from math import acos
from pathlib import Path

from ruabench.core.types import Pose

ASSET_DIR = Path(__file__).parents[2] / "resources" / "B-COFFEE-01"


@lru_cache(maxsize=4)
def _read_landmarks(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["assets"]


def coffee_landmarks():
    return _read_landmarks(ASSET_DIR / "props" / "landmarks.json")


LANDMARKS = coffee_landmarks()
FILTER_FLOOR_M = 0.0035
GROUNDS_SURFACE_M = 0.022
WASTE_INNER_RADIUS_M = 0.035
WASTE_RIM_M = 0.072
PROP_ASSETS = {
    "brewer": "chemex",
    "kettle": "gooseneck_kettle",
    "filter": "filter_paper",
    "grounds_cup": "dosing_cup",
}


def item_pose(item):
    return Pose(tuple(item["position"]), tuple(item.get("orientation_wxyz", (1, 0, 0, 0))))


def marker(state, entity, name):
    return item_pose(state["entities"][entity]).apply(
        LANDMARKS[PROP_ASSETS[entity]]["markers"][name]
    )


def tilt(item):
    return acos(max(-1.0, min(1.0, item_pose(item).apply((0, 0, 1))[2] - item["position"][2])))
