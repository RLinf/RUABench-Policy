"""Camera configuration, wrist mounts, and sensor capture."""

import sys
from time import monotonic as monotonic
from time import perf_counter as perf_counter
from time import process_time as process_time
from time import sleep as sleep
from time import thread_time as thread_time
from types import ModuleType

from ruabench.env.camera import config as _config
from ruabench.env.camera import mounts as _mounts
from ruabench.env.camera import sensors as _sensors
from ruabench.env.camera.config import CameraConfig as CameraConfig
from ruabench.env.camera.config import CameraUtils as CameraUtils
from ruabench.env.camera.mounts import CameraMounts as CameraMounts
from ruabench.env.camera.mounts import WristCameraMounts as WristCameraMounts
from ruabench.env.camera.mounts import look_at_vectors as look_at_vectors
from ruabench.env.camera.sensors import CameraManager as CameraManager

CameraManager.mounts = CameraUtils
look_at_orientation = CameraUtils.look_at_orientation
resolve_orientation = CameraUtils.resolve_orientation
_sensors.bind_facade(sys.modules[__name__])

__all__ = [
    "CameraConfig",
    "CameraManager",
    "CameraMounts",
    "CameraUtils",
    "WristCameraMounts",
    "look_at_orientation",
    "look_at_vectors",
    "resolve_orientation",
]


class _CameraModule(ModuleType):
    """Forward monkeypatches on ruabench.env.camera to its camera submodules."""

    _implementations = (_sensors, _mounts, _config)

    def __getattr__(self, name):
        for implementation in self._implementations:
            if hasattr(implementation, name):
                return getattr(implementation, name)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        handled = False
        for implementation in self._implementations:
            if hasattr(implementation, name):
                setattr(implementation, name, value)
                handled = True
        if not handled or name in vars(self):
            super().__setattr__(name, value)

    def __dir__(self):
        return sorted(set(super().__dir__()).union(*(vars(m) for m in self._implementations)))


sys.modules[__name__].__class__ = _CameraModule
