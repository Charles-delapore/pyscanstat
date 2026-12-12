"""pyscanstat: Pure-CPU spatiotemporal scan statistics engine for Python."""

from .continuous import (
    ContinuousMultimodalScan,
    cosine_drift,
    dequantize_alphaearth,
)
from .io import (
    DUCKDB_SPATIAL_PREAMBLE,
    build_duckdb_spatial_preamble,
    from_duckdb,
    from_geoparquet,
    from_xarray,
    scan_result_to_audit_json,
    scan_result_to_geodataframe,
)
from .likelihood import (
    GumbelInference,
    compute_relative_risk,
    normal_llr,
    poisson_llr,
    rank_scan_llr,
    stp_llr,
)
from .permutation import SpaceTimePermutationScan
from .poisson import HAS_NUMBA, SpaceTimePoissonScan
from .types import ClusterResult, ScanResult

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "HAS_NUMBA",
    "DUCKDB_SPATIAL_PREAMBLE",
    "ClusterResult",
    "ScanResult",
    "poisson_llr",
    "stp_llr",
    "normal_llr",
    "rank_scan_llr",
    "compute_relative_risk",
    "GumbelInference",
    "SpaceTimePoissonScan",
    "SpaceTimePermutationScan",
    "ContinuousMultimodalScan",
    "dequantize_alphaearth",
    "cosine_drift",
    "build_duckdb_spatial_preamble",
    "from_geoparquet",
    "from_duckdb",
    "from_xarray",
    "scan_result_to_geodataframe",
    "scan_result_to_audit_json",
]
