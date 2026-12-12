"""Cloud-native geospatial I/O adapters and audit serializers for pyscanstat.

Supports:
- GeoParquet ingestion via GeoPandas + PyArrow (``from_geoparquet``)
- DuckDB Spatial ingestion with mandatory axis-order preamble
  ``LOAD spatial; SET geometry_always_xy = true;`` (``from_duckdb``, optional dependency)
- Xarray spatiotemporal cube ingestion (``from_xarray``, optional dependency)
- GeoDataFrame cluster geometry export (``scan_result_to_geodataframe``)
- Deterministic JSON audit export (``scan_result_to_audit_json``)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkb
from shapely.geometry import Point

from .types import ScanResult, _json_scalar

DUCKDB_SPATIAL_PREAMBLE = "LOAD spatial;\nSET geometry_always_xy = true;"


def build_duckdb_spatial_preamble() -> str:
    """Return the mandatory DuckDB Spatial initialization SQL preamble."""
    return DUCKDB_SPATIAL_PREAMBLE


def _panel_from_geodataframe(
    gdf: gpd.GeoDataFrame,
    location_col: str,
    time_col: str,
    value_col: str,
    expected_col: str | None = None,
    geometry_col: str = "geometry",
    fill_value: float = 0.0,
) -> dict[str, Any]:
    """Pivot a long-form GeoDataFrame into aligned (N, T) scan matrices."""
    required = [location_col, time_col, value_col, geometry_col]
    if expected_col is not None:
        required.append(expected_col)
    missing = [col for col in required if col not in gdf.columns]
    if missing:
        raise KeyError(f"Missing required columns in GeoDataFrame: {missing}")

    # Preserve deterministic sorted order of locations and time steps
    loc_geom = gdf.drop_duplicates(subset=[location_col]).sort_values(location_col)
    location_ids = loc_geom[location_col].tolist()
    geoms = loc_geom[geometry_col]
    centroids = geoms.centroid
    coords = np.column_stack([centroids.x.to_numpy(dtype=np.float64), centroids.y.to_numpy(dtype=np.float64)])

    time_labels = sorted(gdf[time_col].unique().tolist())

    val_pivot = (
        gdf.pivot_table(
            index=location_col,
            columns=time_col,
            values=value_col,
            aggfunc="sum",
        )
        .reindex(index=location_ids, columns=time_labels)
        .fillna(fill_value)
    )
    values = val_pivot.to_numpy(dtype=np.float64)

    expected = None
    if expected_col is not None:
        exp_pivot = (
            gdf.pivot_table(
                index=location_col,
                columns=time_col,
                values=expected_col,
                aggfunc="sum",
            )
            .reindex(index=location_ids, columns=time_labels)
            .fillna(0.0)
        )
        expected = exp_pivot.to_numpy(dtype=np.float64)

    crs_str = gdf.crs.to_string() if gdf.crs is not None else None
    return {
        "coords": coords,
        "values": values,
        "expected": expected,
        "location_ids": location_ids,
        "time_labels": time_labels,
        "crs": crs_str,
    }


def from_geoparquet(
    path: str | Path,
    location_col: str = "location_id",
    time_col: str = "time_step",
    value_col: str = "cases",
    expected_col: str | None = None,
    geometry_col: str = "geometry",
    fill_value: float = 0.0,
) -> dict[str, Any]:
    """Load a spatiotemporal panel from a GeoParquet file via GeoPandas/PyArrow.

    Returns a dictionary containing ``coords``, ``values``, ``expected``,
    ``location_ids``, ``time_labels``, and ``crs`` ready to pass to any
    ``pyscanstat`` estimator.
    """
    gdf = gpd.read_parquet(path)
    return _panel_from_geodataframe(
        gdf=gdf,
        location_col=location_col,
        time_col=time_col,
        value_col=value_col,
        expected_col=expected_col,
        geometry_col=geometry_col,
        fill_value=fill_value,
    )


def from_duckdb(
    query: str,
    conn: Any | None = None,
    location_col: str = "location_id",
    time_col: str = "time_step",
    value_col: str = "cases",
    expected_col: str | None = None,
    geometry_col: str = "geometry",
    crs: str | None = None,
    fill_value: float = 0.0,
) -> dict[str, Any]:
    """Execute a DuckDB Spatial SQL query and return an aligned scan panel.

    Always emits ``LOAD spatial; SET geometry_always_xy = true;`` on the
    DuckDB connection before running ``query`` to guarantee deterministic
    (lon/x, lat/y) axis ordering.

    Requires the optional ``duckdb`` dependency (``pip install pyscanstat[duckdb]``).
    """
    if conn is None:
        try:
            import duckdb
        except ImportError as exc:
            raise ImportError(
                "duckdb is required for from_duckdb(). "
                "Install it with `pip install pyscanstat[duckdb]`."
            ) from exc
        conn = duckdb.connect()

    conn.execute("LOAD spatial;")
    conn.execute("SET geometry_always_xy = true;")
    df = conn.execute(query).df()

    if geometry_col not in df.columns:
        raise KeyError(f"Query result missing geometry column {geometry_col!r}.")

    raw_geom = df[geometry_col]
    if len(raw_geom) > 0 and isinstance(raw_geom.iloc[0], (bytes, bytearray, memoryview)):
        geoms = [wkb.loads(bytes(g)) for g in raw_geom]
    else:
        geoms = raw_geom

    gdf = gpd.GeoDataFrame(df.copy(), geometry=geoms, crs=crs)
    return _panel_from_geodataframe(
        gdf=gdf,
        location_col=location_col,
        time_col=time_col,
        value_col=value_col,
        expected_col=expected_col,
        geometry_col=geometry_col,
        fill_value=fill_value,
    )


def from_xarray(
    dataset: Any,
    value_var: str | None = None,
    expected_var: str | None = None,
    x_dim: str = "x",
    y_dim: str = "y",
    time_dim: str = "time",
    drop_all_nan: bool = True,
    crs: str | None = None,
) -> dict[str, Any]:
    """Convert an xarray Dataset or DataArray (or path to NetCDF/Zarr) into a scan panel.

    When ``dataset`` is a file path, ``xarray`` must be installed
    (``pip install pyscanstat[xarray]``). When an in-memory xarray-like object is
    supplied, dimensions ``(y_dim, x_dim, time_dim)`` are flattened to ``(N, T)``.
    """
    if isinstance(dataset, (str, Path)):
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "xarray is required to open dataset paths in from_xarray(). "
                "Install it with `pip install pyscanstat[xarray]`."
            ) from exc
        dataset = xr.open_dataset(dataset)

    if value_var is not None:
        da = dataset[value_var]
    else:
        da = dataset

    if time_dim in da.dims:
        da_ordered = da.transpose(y_dim, x_dim, time_dim)
        time_labels = list(da_ordered.coords[time_dim].values)
    else:
        da_ordered = da.transpose(y_dim, x_dim)
        time_labels = [0]

    x_vals = np.asarray(da_ordered.coords[x_dim].values, dtype=np.float64)
    y_vals = np.asarray(da_ordered.coords[y_dim].values, dtype=np.float64)
    xx, yy = np.meshgrid(x_vals, y_vals)
    coords = np.column_stack([xx.ravel(), yy.ravel()])

    arr = np.asarray(da_ordered.values, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    n_y, n_x, n_t = arr.shape
    values = arr.reshape(n_y * n_x, n_t)
    location_ids = [f"r{iy}_c{ix}" for iy in range(n_y) for ix in range(n_x)]

    expected = None
    if expected_var is not None:
        exp_da = dataset[expected_var]
        if time_dim in exp_da.dims:
            exp_arr = np.asarray(exp_da.transpose(y_dim, x_dim, time_dim).values, dtype=np.float64)
        else:
            exp_arr = np.asarray(exp_da.transpose(y_dim, x_dim).values, dtype=np.float64)
            exp_arr = np.repeat(exp_arr[:, :, np.newaxis], n_t, axis=2)
        expected = exp_arr.reshape(n_y * n_x, n_t)

    if drop_all_nan:
        keep = ~np.all(~np.isfinite(values), axis=1)
        coords = coords[keep]
        values = values[keep]
        location_ids = [lid for lid, k in zip(location_ids, keep) if k]
        if expected is not None:
            expected = expected[keep]

    return {
        "coords": coords,
        "values": values,
        "expected": expected,
        "location_ids": location_ids,
        "time_labels": time_labels,
        "crs": crs,
    }


def scan_result_to_geodataframe(
    result: ScanResult,
    crs: str | None = None,
) -> gpd.GeoDataFrame:
    """Convert a ``ScanResult`` into a GeoPandas ``GeoDataFrame`` of cluster cylinders.

    Each row represents one detected cluster with a circular buffer geometry
    centered at ``coords[center_idx]`` with radius ``cluster.radius`` (or a
    ``Point`` when ``radius == 0``).
    """
    target_crs = crs if crs is not None else result.crs
    rows: list[dict[str, Any]] = []
    geometries = []

    for cluster in result.clusters:
        cx, cy = result.coords[cluster.center_idx]
        center_pt = Point(float(cx), float(cy))
        geom = center_pt.buffer(cluster.radius) if cluster.radius > 0.0 else center_pt
        geometries.append(geom)
        row = cluster.to_dict()
        # Store member_ids as JSON string for GeoParquet/GeoJSON compatibility
        row["member_ids"] = json.dumps(row["member_ids"])
        row["member_indices"] = json.dumps(row["member_indices"])
        rows.append(row)

    if not rows:
        return gpd.GeoDataFrame(
            columns=[
                "rank",
                "center_idx",
                "center_id",
                "n_members",
                "member_indices",
                "member_ids",
                "radius",
                "t_start",
                "t_end",
                "time_start_label",
                "time_end_label",
                "observed",
                "expected",
                "relative_risk",
                "mean_in",
                "mean_out",
                "n_observations",
                "llr",
                "p_value_mc",
                "p_value_gumbel",
                "geometry",
            ],
            geometry="geometry",
            crs=target_crs,
        )

    df = pd.DataFrame(rows)
    return gpd.GeoDataFrame(df, geometry=geometries, crs=target_crs)


def scan_result_to_audit_json(
    result: ScanResult,
    path: str | Path | None = None,
    indent: int = 2,
) -> str:
    """Serialize a ``ScanResult`` to a deterministic JSON audit record."""
    from . import __version__

    payload = {
        "pyscanstat_version": __version__,
        "model": result.model,
        "mode": result.mode,
        "tail": result.tail,
        "n_locations": int(result.n_locations),
        "n_times": int(result.n_times),
        "n_simulations": int(result.n_simulations),
        "crs": result.crs,
        "gumbel_params": result.gumbel_params,
        "null_max_llr_summary": (
            {
                "mean": float(np.mean(result.null_max_llrs)),
                "std": float(np.std(result.null_max_llrs, ddof=1))
                if result.null_max_llrs.size >= 2
                else 0.0,
                "p95": float(np.quantile(result.null_max_llrs, 0.95)),
                "max": float(np.max(result.null_max_llrs)),
            }
            if result.null_max_llrs.size > 0
            else None
        ),
        "clusters": [c.to_dict() for c in result.clusters],
        "metadata": {k: _json_scalar(v) for k, v in result.metadata.items()},
    }
    text = json.dumps(payload, indent=indent, sort_keys=True)
    if path is not None:
        Path(path).write_text(text + "\n", encoding="utf-8")
    return text
