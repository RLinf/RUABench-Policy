from ruabench.env.scene.scene_manager import SceneManager
from ruabench.env.scene.scene_types import EntitySpec, SceneSpec

__all__ = ["EntitySpec", "SceneManager", "SceneSpec"]


def __getattr__(name):
    if name == "contact_reader":
        from ruabench.env.scene import physics

        return physics.contact_reader
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
