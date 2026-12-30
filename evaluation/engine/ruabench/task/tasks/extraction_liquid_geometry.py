"""Compatibility exports for the shared extraction liquid geometry implementation."""

from ruabench.task.shared.domain.extraction_liquid_geometry import CYLINDER_SIDES as CYLINDER_SIDES
from ruabench.task.shared.domain.extraction_liquid_geometry import PROFILE_SIDES as PROFILE_SIDES
from ruabench.task.shared.domain.extraction_liquid_geometry import TRIANGLE_SLOTS as TRIANGLE_SLOTS
from ruabench.task.shared.domain.extraction_liquid_geometry import (
    VOLUME_TOLERANCE_ML as VOLUME_TOLERANCE_ML,
)
from ruabench.task.shared.domain.extraction_liquid_geometry import (
    cavity,
    clipped_faces,
    plane_solver,
    triangulate_faces,
)
from ruabench.task.shared.domain.extraction_liquid_geometry import (
    liquid_mesh_points as liquid_mesh_points,
)
from ruabench.task.shared.domain.extraction_liquid_geometry import mesh_volume_ml as mesh_volume_ml

_cavity = cavity

_clipped_faces = clipped_faces

_plane_solver = plane_solver

_triangulate_faces = triangulate_faces
