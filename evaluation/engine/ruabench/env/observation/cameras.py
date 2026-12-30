"""Camera capture adapters that do not start the renderer or simulator."""

from collections.abc import Callable
from typing import Any

from .protocol import SensorKind, SensorSpec


class CameraSensor:
    def __init__(self, name: str, capture: Callable[[Any], Any]) -> None:
        self.spec = SensorSpec(name, SensorKind.CAMERA)
        self.read = capture

    @staticmethod
    def capture_view(renderer, slot_index, view):
        """Capture a single slot in the legacy observation format."""
        import numpy as np

        image = {"rgb": renderer.snapshot(slot_index, view)}
        if renderer.depth_buffers is not None:
            depth = renderer.snapshot_depth(slot_index, view).astype(np.float32, copy=False)
            if depth.ndim == 2:
                depth = depth[..., None]
            valid = np.isfinite(depth) & (depth > 0)
            depth[~valid] = 0
            image.update(depth=depth, depth_valid=valid)
        return image
