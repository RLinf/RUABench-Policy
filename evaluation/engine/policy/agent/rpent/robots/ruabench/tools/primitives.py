"""Compatibility exports for the legacy direct primitive API."""

from robots.ruabench.tools.primitives_bimanual import (
    BimanualPrimitives as RUABenchPrimitives,
)
from robots.ruabench.tools.primitives_bimanual import (
    _angles,
    _sharpa_synergy_positions,
)

__all__ = ["RUABenchPrimitives", "_angles", "_sharpa_synergy_positions"]
