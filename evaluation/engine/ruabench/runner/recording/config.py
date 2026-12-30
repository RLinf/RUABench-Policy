"""Recording configuration compatibility exports."""

from typing import TYPE_CHECKING

from ruabench.core.config import validate_recording as validate_recording

if TYPE_CHECKING:
    from ruabench.runner.config import EpisodeConfig as EpisodeConfig

__all__ = ["EpisodeConfig", "validate_recording"]


def __getattr__(name):
    if name == "EpisodeConfig":
        from ruabench.runner.config import EpisodeConfig

        return EpisodeConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
