"""Compatibility exports for the shared b coffee liquids implementation."""

from ruabench.task.shared.domain.b_coffee_liquids import CELLULOSE_IOR as CELLULOSE_IOR
from ruabench.task.shared.domain.b_coffee_liquids import COFFEE_STAIN_RGB as COFFEE_STAIN_RGB
from ruabench.task.shared.domain.b_coffee_liquids import DRY_FILTER_RGB as DRY_FILTER_RGB
from ruabench.task.shared.domain.b_coffee_liquids import OPTICAL_WALL_GAP_M as OPTICAL_WALL_GAP_M
from ruabench.task.shared.domain.b_coffee_liquids import PROFILE as PROFILE
from ruabench.task.shared.domain.b_coffee_liquids import SHEET_RINGS as SHEET_RINGS
from ruabench.task.shared.domain.b_coffee_liquids import SHEET_SEGMENTS as SHEET_SEGMENTS
from ruabench.task.shared.domain.b_coffee_liquids import SHEET_TRIANGLES as SHEET_TRIANGLES
from ruabench.task.shared.domain.b_coffee_liquids import STREAM_RINGS as STREAM_RINGS
from ruabench.task.shared.domain.b_coffee_liquids import STREAM_SEGMENTS as STREAM_SEGMENTS
from ruabench.task.shared.domain.b_coffee_liquids import STREAM_TRIANGLES as STREAM_TRIANGLES
from ruabench.task.shared.domain.b_coffee_liquids import TRIANGLE_SLOTS as TRIANGLE_SLOTS
from ruabench.task.shared.domain.b_coffee_liquids import WATER_IOR as WATER_IOR
from ruabench.task.shared.domain.b_coffee_liquids import advance_slosh as advance_slosh
from ruabench.task.shared.domain.b_coffee_liquids import (
    airborne_stream_mesh_points as airborne_stream_mesh_points,
)
from ruabench.task.shared.domain.b_coffee_liquids import liquid_mesh_points as liquid_mesh_points
from ruabench.task.shared.domain.b_coffee_liquids import retained_volume_ml as retained_volume_ml
from ruabench.task.shared.domain.b_coffee_liquids import rotation_matrix as rotation_matrix
from ruabench.task.shared.domain.b_coffee_liquids import sheet_face_indices as sheet_face_indices
from ruabench.task.shared.domain.b_coffee_liquids import (
    slurry_sheet_mesh_points as slurry_sheet_mesh_points,
)
from ruabench.task.shared.domain.b_coffee_liquids import stream_face_indices as stream_face_indices
from ruabench.task.shared.domain.b_coffee_liquids import vessel_calmness as vessel_calmness
from ruabench.task.shared.domain.b_coffee_liquids import (
    waste_sheet_mesh_points as waste_sheet_mesh_points,
)
from ruabench.task.shared.domain.b_coffee_liquids import wet_albedo as wet_albedo
from ruabench.task.shared.domain.b_coffee_liquids import wet_paper_albedo as wet_paper_albedo
from ruabench.task.shared.domain.extraction_liquid_geometry import (
    cavity,
    clipped_faces,
    plane_solver,
    triangulate_faces,
)

_cavity = cavity

_clipped_faces = clipped_faces

_plane_solver = plane_solver

_triangulate_faces = triangulate_faces
