"""runout: FP64-exact GPU CAD assembly & manufacturability verification on NVIDIA Warp."""
from __future__ import annotations

from .assembly import check_assembly_geometry_gpu, check_step_assembly_geometry_gpu
from .cache import RunoutContentCache, compute_runout_cache_key, mesh_digest_sha256
from .distance import (
    overlap_volume_mm3,
    pair_distance_batch_gpu,
    pair_distance_gpu,
    pair_distance_poses_batch_gpu,
    pair_distance_poses_gpu,
)
from .escape import (
    EscapeCandidateResult,
    EscapeDirectionResult,
    fibonacci_sphere_directions,
    find_escape_direction_gpu,
)
from .gradients import PairGradientResult, pair_clearance_gradient_gpu
from .helical import (
    HelicalResult,
    HelicalStageSpec,
    MultiStageHelicalResult,
    check_helical_removable_gpu,
    check_multi_stage_helical_gpu,
)
from .mesh_io import (
    export_overlap_stl,
    load_3mf,
    load_glb,
    load_mesh,
    load_obj,
    load_part_from_file,
    load_stl,
    overlap_mesh_fp64,
    write_binary_stl,
)
from .part import GpuBvhPart
from .rl_env import (
    BayonetLockInsertionEnv,
    InsertionEnv,
    InsertionEnvConfig,
    InsertionStepResult,
    PegInHoleInsertionEnv,
    SplinedShaftInsertionEnv,
)
from .runtime import fp64_precision_self_test, resolve_device, warp_available
from .step_io import extract_step_surface_mesh
from .swept import check_assembly_sequence_gpu, check_removable_gpu
from .types import (
    DEFAULT_CREASE_ANGLE_DEG,
    DEFAULT_WALL_OPENING_MAX_DEG,
    OVERLAP_TOL_MM3,
    PRECISION_PRESETS,
    AssemblyGeometryResult,
    AssemblySequenceResult,
    BoltCircleSpec,
    CoaxialBoreSpec,
    CoaxialityResult,
    KeepOutCheckResult,
    KeepOutSpec,
    PairDistanceResult,
    PairGeometryResult,
    PrecisionPreset,
    SequenceStepResult,
    SequenceStepSpec,
    StepAssemblyGeometryResult,
    WallThicknessResult,
    resolve_precision_preset,
)
from .wall_thickness import check_wall_thickness_gpu

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RunoutContentCache",
    "compute_runout_cache_key",
    "mesh_digest_sha256",
    "InsertionEnvConfig",
    "InsertionStepResult",
    "InsertionEnv",
    "PegInHoleInsertionEnv",
    "SplinedShaftInsertionEnv",
    "BayonetLockInsertionEnv",
    "OVERLAP_TOL_MM3",
    "DEFAULT_WALL_OPENING_MAX_DEG",
    "DEFAULT_CREASE_ANGLE_DEG",
    "PRECISION_PRESETS",
    "PrecisionPreset",
    "resolve_precision_preset",
    "warp_available",
    "resolve_device",
    "fp64_precision_self_test",
    "extract_step_surface_mesh",
    "GpuBvhPart",
    "PairDistanceResult",
    "SequenceStepSpec",
    "SequenceStepResult",
    "AssemblySequenceResult",
    "KeepOutSpec",
    "KeepOutCheckResult",
    "CoaxialBoreSpec",
    "BoltCircleSpec",
    "CoaxialityResult",
    "PairGeometryResult",
    "AssemblyGeometryResult",
    "StepAssemblyGeometryResult",
    "WallThicknessResult",
    "overlap_volume_mm3",
    "overlap_mesh_fp64",
    "export_overlap_stl",
    "load_stl",
    "load_obj",
    "load_3mf",
    "load_glb",
    "load_mesh",
    "write_binary_stl",
    "load_part_from_file",
    "pair_distance_gpu",
    "pair_distance_batch_gpu",
    "pair_distance_poses_batch_gpu",
    "pair_distance_poses_gpu",
    "check_removable_gpu",
    "check_assembly_sequence_gpu",
    "check_assembly_geometry_gpu",
    "check_step_assembly_geometry_gpu",
    "check_wall_thickness_gpu",
    "EscapeCandidateResult",
    "EscapeDirectionResult",
    "fibonacci_sphere_directions",
    "find_escape_direction_gpu",
    "HelicalResult",
    "HelicalStageSpec",
    "MultiStageHelicalResult",
    "check_helical_removable_gpu",
    "check_multi_stage_helical_gpu",
    "PairGradientResult",
    "pair_clearance_gradient_gpu",
]
