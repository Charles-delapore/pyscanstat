"""Core result dataclasses for pyscanstat."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class ClusterResult:
    """A single detected spatiotemporal cluster cylinder."""

    rank: int
    center_idx: int
    center_id: Any
    member_indices: list[int]
    member_ids: list[Any]
    radius: float
    t_start: int
    t_end: int
    time_start_label: Any
    time_end_label: Any
    observed: float
    expected: float
    llr: float
    p_value_mc: float
    p_value_gumbel: float | None = None
    relative_risk: float | None = None
    mean_in: float | None = None
    mean_out: float | None = None
    n_observations: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize cluster attributes to a JSON-compatible dictionary."""
        return {
            "rank": int(self.rank),
            "center_idx": int(self.center_idx),
            "center_id": _json_scalar(self.center_id),
            "n_members": len(self.member_indices),
            "member_indices": [int(i) for i in self.member_indices],
            "member_ids": [_json_scalar(m) for m in self.member_ids],
            "radius": float(self.radius),
            "t_start": int(self.t_start),
            "t_end": int(self.t_end),
            "time_start_label": _json_scalar(self.time_start_label),
            "time_end_label": _json_scalar(self.time_end_label),
            "observed": float(self.observed),
            "expected": float(self.expected),
            "relative_risk": None if self.relative_risk is None else float(self.relative_risk),
            "mean_in": None if self.mean_in is None else float(self.mean_in),
            "mean_out": None if self.mean_out is None else float(self.mean_out),
            "n_observations": int(self.n_observations),
            "llr": float(self.llr),
            "p_value_mc": float(self.p_value_mc),
            "p_value_gumbel": None if self.p_value_gumbel is None else float(self.p_value_gumbel),
        }


@dataclass
class ScanResult:
    """Complete output of a spatiotemporal scan statistic run."""

    model: str
    mode: str
    tail: str
    clusters: list[ClusterResult]
    null_max_llrs: np.ndarray
    gumbel_params: dict[str, Any] | None
    n_locations: int
    n_times: int
    n_simulations: int
    coords: np.ndarray
    location_ids: list[Any]
    time_labels: list[Any]
    crs: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_cluster(self) -> ClusterResult | None:
        """Return the most likely (rank-1) cluster, or None if no cluster was detected."""
        return self.clusters[0] if self.clusters else None

    def to_geodataframe(self, crs: str | None = None):
        """Convert detected clusters into a GeoPandas GeoDataFrame."""
        from .io import scan_result_to_geodataframe

        return scan_result_to_geodataframe(self, crs=crs)

    def to_audit_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        """Serialize the full scan result to a deterministic audit JSON string."""
        from .io import scan_result_to_audit_json

        return scan_result_to_audit_json(self, path=path, indent=indent)


def _json_scalar(value: Any) -> Any:
    """Convert NumPy or timestamp scalars into plain JSON-serializable values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        return None if np.isnan(val) else val
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value
