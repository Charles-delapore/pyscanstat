"""Continuous & Multimodal Spatiotemporal Scan Statistics.

Implements:
- Exact Gaussian/Normal continuous scan statistic (Kulldorff, Huang & Konty 2009)
- Non-parametric Wilcoxon-Mann-Whitney rank scan for heavy-tailed or embedding
  cosine-drift surfaces
- Google AlphaEarth Foundations int8 dequantization with -128 NoData masking:
      deq = ((val / 127.5) ** 2) * sign(val)
- Unit-sphere cosine drift computation for multimodal geospatial embeddings
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy import stats

from .likelihood import GumbelInference, TailType, normal_llr, rank_scan_llr
from .poisson import ModeType, _build_knn, _build_time_windows, _prefix_sums_time
from .types import ClusterResult, ScanResult

ContinuousStatType = Literal["normal", "rank"]


def dequantize_alphaearth(
    int8_array: np.ndarray,
    nodata: int = -128,
    dtype: np.dtype | type = np.float64,
) -> np.ndarray:
    """Dequantize AlphaEarth Foundations int8 embedding arrays to floating point.

    Applies the exact quadratic signed dequantization formula:
        ``((val / 127.5) ** 2) * sign(val)``
    while masking ``nodata`` (default ``-128``) entries as ``np.nan``.

    Parameters
    ----------
    int8_array : ndarray
        Quantized int8 (or integer) embedding array of arbitrary shape (e.g., (N, 64)).
    nodata : int, default -128
        Sentinel value representing missing/NoData pixels.
    dtype : numpy dtype, default np.float64
        Output floating-point dtype.

    Returns
    -------
    ndarray
        Dequantized floating-point array with ``np.nan`` at NoData positions.
    """
    raw = np.asarray(int8_array)
    nodata_mask = raw == nodata
    val = raw.astype(np.float64)
    deq = ((val / 127.5) ** 2) * np.sign(val)
    deq[nodata_mask] = np.nan
    return deq.astype(dtype, copy=False)


def cosine_drift(
    emb_t0: np.ndarray,
    emb_t1: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute unit-sphere cosine drift ``1 - cos_sim(emb_t0, emb_t1)`` along the last axis.

    Parameters
    ----------
    emb_t0 : ndarray of shape (..., D)
        Baseline embedding vectors (e.g. 64D AlphaEarth embeddings at time t0).
    emb_t1 : ndarray of shape (..., D)
        Comparison embedding vectors at time t1, matching the shape of ``emb_t0``.
    eps : float, default 1e-12
        Numerical floor for vector L2 norms.

    Returns
    -------
    ndarray of shape (...)
        Cosine drift in ``[0.0, 2.0]``, with ``np.nan`` wherever either input vector
        contains NaN or has zero norm (< eps).
    """
    a = np.asarray(emb_t0, dtype=np.float64)
    b = np.asarray(emb_t1, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"emb_t0 and emb_t1 must have identical shapes; got {a.shape} vs {b.shape}")
    if a.ndim < 1:
        raise ValueError("Embeddings must have at least 1 dimension (embedding axis).")

    invalid = np.any(~np.isfinite(a), axis=-1) | np.any(~np.isfinite(b), axis=-1)
    a_safe = np.where(np.isfinite(a), a, 0.0)
    b_safe = np.where(np.isfinite(b), b, 0.0)

    norm_a = np.linalg.norm(a_safe, axis=-1)
    norm_b = np.linalg.norm(b_safe, axis=-1)
    zero_norm = (norm_a < eps) | (norm_b < eps)
    invalid = invalid | zero_norm

    denom = np.maximum(norm_a * norm_b, eps)
    dot = np.sum(a_safe * b_safe, axis=-1)
    cos_sim = np.clip(dot / denom, -1.0, 1.0)
    drift = 1.0 - cos_sim
    drift = np.where(invalid, np.nan, drift)
    return drift


def _compute_tie_correction(ranks: np.ndarray, n_total: int) -> float:
    """Compute Wilcoxon variance tie-correction factor sum(t_k^3 - t_k) / (N*(N-1))."""
    if n_total <= 1:
        return 0.0
    _, counts = np.unique(ranks, return_counts=True)
    tied = counts[counts > 1].astype(np.float64)
    if tied.size == 0:
        return 0.0
    return float(np.sum(tied**3 - tied) / (float(n_total) * float(n_total - 1)))


class ContinuousMultimodalScan:
    """Continuous Gaussian and non-parametric rank spatiotemporal scan statistic.

    Designed for continuous environmental fields and multimodal geospatial
    embedding drift surfaces (e.g., 64D unit-sphere cosine drift). Automatically
    handles NaN / NoData cells via masked prefix sums.

    Parameters
    ----------
    statistic : {'normal', 'rank'}, default 'normal'
        'normal' computes the exact Kulldorff, Huang & Konty (2009) Gaussian LLR.
        'rank' computes the distribution-free Wilcoxon-Mann-Whitney rank scan LLR.
    mode : {'retrospective', 'prospective'}, default 'retrospective'
        'retrospective' scans all valid time windows; 'prospective' anchors to T - 1.
    tail : {'high', 'low', 'both'}, default 'high'
        Direction of anomaly to detect.
    max_spatial_frac : float, default 0.5
        Maximum fraction of spatial locations in a candidate cylinder.
    max_spatial_k : int or None, default None
        Explicit cap on spatial k-nearest neighbors per center.
    min_spatial_k : int, default 1
        Minimum spatial locations in a cylinder.
    min_temporal_window : int, default 1
        Minimum temporal window length.
    max_temporal_window : int or None, default None
        Maximum temporal window length.
    n_simulations : int, default 99
        Number of permutation Monte Carlo replicates under H0.
    gumbel_method : {'moments', 'mle'}, default 'moments'
        Fitting method for semi-parametric Gumbel p-values.
    max_secondary_clusters : int, default 5
        Maximum number of secondary non-overlapping clusters to return.
    allow_overlap : bool, default False
        Whether secondary clusters may spatially overlap higher-ranked clusters.
    seed : int or None, default None
        Random seed for reproducible permutation testing.
    """

    def __init__(
        self,
        statistic: ContinuousStatType = "normal",
        mode: ModeType = "retrospective",
        tail: TailType = "high",
        max_spatial_frac: float = 0.5,
        max_spatial_k: int | None = None,
        min_spatial_k: int = 1,
        min_temporal_window: int = 1,
        max_temporal_window: int | None = None,
        n_simulations: int = 99,
        gumbel_method: Literal["moments", "mle"] = "moments",
        max_secondary_clusters: int = 5,
        allow_overlap: bool = False,
        seed: int | None = None,
    ) -> None:
        if statistic not in ("normal", "rank"):
            raise ValueError(f"statistic must be 'normal' or 'rank'; got {statistic!r}")
        if mode not in ("retrospective", "prospective"):
            raise ValueError(f"mode must be 'retrospective' or 'prospective'; got {mode!r}")
        if tail not in ("high", "low", "both"):
            raise ValueError(f"tail must be 'high', 'low', or 'both'; got {tail!r}")
        if not (0.0 < max_spatial_frac <= 1.0):
            raise ValueError("max_spatial_frac must be in (0, 1].")
        if min_spatial_k < 1:
            raise ValueError("min_spatial_k must be >= 1.")
        if min_temporal_window < 1:
            raise ValueError("min_temporal_window must be >= 1.")
        if n_simulations < 0:
            raise ValueError("n_simulations must be >= 0.")

        self.statistic = statistic
        self.mode = mode
        self.tail = tail
        self.max_spatial_frac = max_spatial_frac
        self.max_spatial_k = max_spatial_k
        self.min_spatial_k = min_spatial_k
        self.min_temporal_window = min_temporal_window
        self.max_temporal_window = max_temporal_window
        self.n_simulations = n_simulations
        self.gumbel_method = gumbel_method
        self.max_secondary_clusters = max_secondary_clusters
        self.allow_overlap = allow_overlap
        self.seed = seed

    def _eval_llr_matrix(
        self,
        cum_n: np.ndarray,
        cum_s: np.ndarray,
        n_total: int,
        sum_total: float,
        sum_sq_total: float,
        tie_correction: float,
    ) -> np.ndarray:
        if self.statistic == "normal":
            return normal_llr(
                n_in=cum_n,
                sum_in=cum_s,
                n_total=n_total,
                sum_total=sum_total,
                sum_sq_total=sum_sq_total,
                tail=self.tail,
            )
        return rank_scan_llr(
            n_in=cum_n,
            rank_sum_in=cum_s,
            n_total=n_total,
            tie_correction=tie_correction,
            tail=self.tail,
        )

    def _scan_observed(
        self,
        prefix_s: np.ndarray,
        prefix_n: np.ndarray,
        prefix_raw: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        n_total: int,
        sum_total: float,
        sum_sq_total: float,
        tie_correction: float,
    ) -> list[tuple[float, int, int, int, int, float, float, int]]:
        """Scan observed values and return best candidate cylinder per center."""
        n_locs, k_max = knn_idx.shape
        k_slice = slice(self.min_spatial_k - 1, k_max)

        best_llr = np.full(n_locs, -1.0, dtype=np.float64)
        best_k = np.zeros(n_locs, dtype=np.int64)
        best_t0 = np.zeros(n_locs, dtype=np.int64)
        best_t1 = np.zeros(n_locs, dtype=np.int64)
        best_raw_sum = np.zeros(n_locs, dtype=np.float64)
        best_n = np.zeros(n_locs, dtype=np.int64)

        for t0, t1 in windows:
            w_s = prefix_s[:, t1 + 1] - prefix_s[:, t0]
            w_n = prefix_n[:, t1 + 1] - prefix_n[:, t0]
            w_raw = prefix_raw[:, t1 + 1] - prefix_raw[:, t0]

            cum_s = np.cumsum(w_s[knn_idx], axis=1)
            cum_n = np.cumsum(w_n[knn_idx], axis=1)
            cum_raw = np.cumsum(w_raw[knn_idx], axis=1)

            llr_mat = self._eval_llr_matrix(
                cum_n[:, k_slice],
                cum_s[:, k_slice],
                n_total,
                sum_total,
                sum_sq_total,
                tie_correction,
            )
            row_best_rel = np.argmax(llr_mat, axis=1)
            row_best_val = llr_mat[np.arange(n_locs), row_best_rel]
            row_best_k = row_best_rel + (self.min_spatial_k - 1)

            improved = row_best_val > best_llr
            if np.any(improved):
                idx_imp = np.nonzero(improved)[0]
                k_imp = row_best_k[idx_imp]
                best_llr[idx_imp] = row_best_val[idx_imp]
                best_k[idx_imp] = k_imp
                best_t0[idx_imp] = t0
                best_t1[idx_imp] = t1
                best_raw_sum[idx_imp] = cum_raw[idx_imp, k_imp]
                best_n[idx_imp] = cum_n[idx_imp, k_imp].astype(np.int64)

        candidates: list[tuple[float, int, int, int, int, float, float, int]] = []
        raw_total = float(prefix_raw[:, -1].sum())
        for i in range(n_locs):
            if best_llr[i] > 0.0 and best_n[i] > 0:
                n_in = int(best_n[i])
                n_out = n_total - n_in
                raw_in = float(best_raw_sum[i])
                mean_in = raw_in / n_in
                mean_out = (raw_total - raw_in) / n_out if n_out > 0 else float("nan")
                candidates.append(
                    (
                        float(best_llr[i]),
                        int(i),
                        int(best_k[i]),
                        int(best_t0[i]),
                        int(best_t1[i]),
                        mean_in,
                        mean_out,
                        n_in,
                    )
                )
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates

    def _scan_max_llr(
        self,
        prefix_s: np.ndarray,
        prefix_n: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        n_total: int,
        sum_total: float,
        sum_sq_total: float,
        tie_correction: float,
    ) -> float:
        k_max = knn_idx.shape[1]
        k_slice = slice(self.min_spatial_k - 1, k_max)
        max_llr = 0.0
        for t0, t1 in windows:
            w_s = prefix_s[:, t1 + 1] - prefix_s[:, t0]
            w_n = prefix_n[:, t1 + 1] - prefix_n[:, t0]
            cum_s = np.cumsum(w_s[knn_idx], axis=1)[:, k_slice]
            cum_n = np.cumsum(w_n[knn_idx], axis=1)[:, k_slice]
            llr_mat = self._eval_llr_matrix(
                cum_n, cum_s, n_total, sum_total, sum_sq_total, tie_correction
            )
            win_max = float(np.max(llr_mat))
            if win_max > max_llr:
                max_llr = win_max
        return max_llr

    def fit(
        self,
        coords: np.ndarray,
        values: np.ndarray,
        location_ids: Sequence[Any] | None = None,
        time_labels: Sequence[Any] | None = None,
        crs: str | None = None,
    ) -> ScanResult:
        """Fit the continuous or rank-based spatiotemporal scan model.

        Parameters
        ----------
        coords : ndarray of shape (N, 2)
            Planar (x, y) coordinates for N locations.
        values : ndarray of shape (N,) or (N, T)
            Continuous observations (e.g. embedding cosine drift). NaNs are
            automatically masked as missing/NoData.
        location_ids : sequence of length N, optional
            Identifiers for each location.
        time_labels : sequence of length T, optional
            Labels for each time step.
        crs : str, optional
            Coordinate reference system identifier.
        """
        coords_arr = np.asarray(coords, dtype=np.float64)
        vals_arr = np.asarray(values, dtype=np.float64)
        if vals_arr.ndim == 1:
            vals_arr = vals_arr[:, np.newaxis]
        if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2); got {coords_arr.shape}")
        if vals_arr.ndim != 2 or vals_arr.shape[0] != coords_arr.shape[0]:
            raise ValueError(
                f"values must have shape (N, T) matching coords N={coords_arr.shape[0]}; "
                f"got {vals_arr.shape}"
            )

        n_locs, n_times = vals_arr.shape
        valid_mask = np.isfinite(vals_arr)
        n_total = int(np.sum(valid_mask))
        if n_total < 3:
            raise ValueError("ContinuousMultimodalScan requires at least 3 finite observations.")

        loc_ids = list(range(n_locs)) if location_ids is None else list(location_ids)
        t_labels = list(range(n_times)) if time_labels is None else list(time_labels)

        k_max = (
            min(n_locs, self.max_spatial_k)
            if self.max_spatial_k is not None
            else max(self.min_spatial_k, int(math.floor(self.max_spatial_frac * n_locs)))
        )
        k_max = max(1, min(k_max, n_locs))
        max_t = (
            min(n_times, self.max_temporal_window)
            if self.max_temporal_window is not None
            else (n_times if self.mode == "prospective" else max(1, n_times // 2))
        )
        max_t = max(self.min_temporal_window, min(max_t, n_times))

        knn_idx, knn_dist = _build_knn(coords_arr, k_max)
        windows = _build_time_windows(n_times, self.mode, self.min_temporal_window, max_t)

        valid_vals = vals_arr[valid_mask]
        raw_zeroed = np.where(valid_mask, vals_arr, 0.0)
        prefix_raw = _prefix_sums_time(raw_zeroed)
        prefix_n = _prefix_sums_time(valid_mask.astype(np.float64))

        tie_correction = 0.0
        if self.statistic == "normal":
            stat_vals = valid_vals
            stat_grid = raw_zeroed
        else:
            ranks = stats.rankdata(valid_vals, method="average")
            tie_correction = _compute_tie_correction(ranks, n_total)
            stat_vals = ranks
            stat_grid = np.zeros_like(vals_arr, dtype=np.float64)
            stat_grid[valid_mask] = ranks

        sum_total = float(np.sum(stat_vals))
        sum_sq_total = float(np.sum(stat_vals * stat_vals))
        global_mean_raw = float(np.mean(valid_vals))
        prefix_s = _prefix_sums_time(stat_grid)

        candidates = self._scan_observed(
            prefix_s,
            prefix_n,
            prefix_raw,
            knn_idx,
            windows,
            n_total,
            sum_total,
            sum_sq_total,
            tie_correction,
        )

        # Permutation Monte Carlo test preserving the exact valid/NoData mask
        null_max_llrs = np.zeros(self.n_simulations, dtype=np.float64)
        if self.n_simulations > 0:
            rng = np.random.default_rng(self.seed)
            sim_grid = np.zeros_like(vals_arr, dtype=np.float64)
            for sim in range(self.n_simulations):
                sim_grid[valid_mask] = rng.permutation(stat_vals)
                sim_prefix_s = _prefix_sums_time(sim_grid)
                null_max_llrs[sim] = self._scan_max_llr(
                    sim_prefix_s,
                    prefix_n,
                    knn_idx,
                    windows,
                    n_total,
                    sum_total,
                    sum_sq_total,
                    tie_correction,
                )

        gumbel: GumbelInference | None = None
        if self.n_simulations >= 2:
            gumbel = GumbelInference(method=self.gumbel_method).fit(null_max_llrs)

        clusters: list[ClusterResult] = []
        used_members: set[int] = set()
        max_clusters = 1 + max(0, self.max_secondary_clusters)

        for llr_val, center_idx, k_pos, t0, t1, mean_in, mean_out, n_in in candidates:
            members = [int(m) for m in knn_idx[center_idx, : k_pos + 1]]
            if not self.allow_overlap and used_members.intersection(members):
                continue

            p_mc = (
                float((1 + np.sum(null_max_llrs >= llr_val)) / (self.n_simulations + 1))
                if self.n_simulations > 0
                else float("nan")
            )
            p_gumbel = float(gumbel.p_value(llr_val)) if gumbel is not None else None

            clusters.append(
                ClusterResult(
                    rank=len(clusters) + 1,
                    center_idx=center_idx,
                    center_id=loc_ids[center_idx],
                    member_indices=members,
                    member_ids=[loc_ids[m] for m in members],
                    radius=float(knn_dist[center_idx, k_pos]),
                    t_start=t0,
                    t_end=t1,
                    time_start_label=t_labels[t0],
                    time_end_label=t_labels[t1],
                    observed=float(mean_in * n_in),
                    expected=float(global_mean_raw * n_in),
                    relative_risk=None,
                    mean_in=mean_in,
                    mean_out=mean_out,
                    n_observations=n_in,
                    llr=llr_val,
                    p_value_mc=p_mc,
                    p_value_gumbel=p_gumbel,
                )
            )
            used_members.update(members)
            if len(clusters) >= max_clusters:
                break

        return ScanResult(
            model=f"continuous_{self.statistic}",
            mode=self.mode,
            tail=self.tail,
            clusters=clusters,
            null_max_llrs=null_max_llrs,
            gumbel_params=gumbel.params if gumbel is not None else None,
            n_locations=n_locs,
            n_times=n_times,
            n_simulations=self.n_simulations,
            coords=coords_arr,
            location_ids=loc_ids,
            time_labels=t_labels,
            crs=crs,
            metadata={
                "statistic": self.statistic,
                "n_valid_observations": n_total,
                "global_mean": global_mean_raw,
                "k_max": k_max,
                "max_temporal_window": max_t,
                "n_temporal_windows": int(windows.shape[0]),
            },
        )

    def fit_embeddings(
        self,
        coords: np.ndarray,
        emb_t0: np.ndarray,
        emb_t1: np.ndarray,
        location_ids: Sequence[Any] | None = None,
        time_labels: Sequence[Any] | None = None,
        crs: str | None = None,
    ) -> ScanResult:
        """Compute unit-sphere cosine drift between embeddings and run continuous scan."""
        drift = cosine_drift(emb_t0, emb_t1)
        return self.fit(
            coords=coords,
            values=drift,
            location_ids=location_ids,
            time_labels=time_labels,
            crs=crs,
        )
