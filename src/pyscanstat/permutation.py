"""Denominator-Free Space-Time Permutation Scan Statistic (Kulldorff et al. 2005).

Requires only case counts across space and time (no population-at-risk denominator).
Computes exact marginal expectations:
    mu_z = (1 / C) * sum_{(i,t) in Z} c_i * c_t
         = (1 / C) * (sum_{i in S} c_i) * (sum_{t in T_w} c_t)
and evaluates statistical significance via fixed-marginal Monte Carlo permutation
of case timestamps across observed spatial locations.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np

from .likelihood import (
    GumbelInference,
    TailType,
    compute_relative_risk,
    stp_llr,
)
from .poisson import ModeType, _build_knn, _build_time_windows, _prefix_sums_time
from .types import ClusterResult, ScanResult


class SpaceTimePermutationScan:
    """Denominator-free Space-Time Permutation scan statistic (Kulldorff et al. 2005).

    Parameters
    ----------
    mode : {'retrospective', 'prospective'}, default 'retrospective'
        'retrospective' scans all valid time windows; 'prospective' anchors
        all candidate cylinders to the final time step.
    tail : {'high', 'low', 'both'}, default 'high'
        Direction of space-time interaction anomaly to test.
    max_spatial_frac : float, default 0.5
        Maximum fraction of spatial locations in a candidate cylinder.
    max_spatial_k : int or None, default None
        Explicit cap on spatial k-nearest neighbors per center.
    min_spatial_k : int, default 1
        Minimum number of locations in a candidate cylinder.
    min_temporal_window : int, default 1
        Minimum temporal window length (in time steps).
    max_temporal_window : int or None, default None
        Maximum temporal window length (in time steps).
    n_simulations : int, default 99
        Number of fixed-marginal Monte Carlo permutations under H0.
    gumbel_method : {'moments', 'mle'}, default 'moments'
        Fitting method for semi-parametric Gumbel p-values.
    max_secondary_clusters : int, default 5
        Maximum number of secondary non-overlapping clusters to extract.
    allow_overlap : bool, default False
        Whether secondary clusters may spatially overlap higher-ranked clusters.
    seed : int or None, default None
        Random seed for reproducible permutation testing.
    """

    def __init__(
        self,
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

    def _scan_observed(
        self,
        prefix_c: np.ndarray,
        cum_spatial_marginals: np.ndarray,
        prefix_temporal_marginals: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        total_c: float,
    ) -> list[tuple[float, int, int, int, int, float, float]]:
        """Scan observed space-time counts using exact marginal expectations mu_z."""
        n_locs, k_max = knn_idx.shape
        k_slice = slice(self.min_spatial_k - 1, k_max)

        best_llr = np.full(n_locs, -1.0, dtype=np.float64)
        best_k = np.zeros(n_locs, dtype=np.int64)
        best_t0 = np.zeros(n_locs, dtype=np.int64)
        best_t1 = np.zeros(n_locs, dtype=np.int64)
        best_c = np.zeros(n_locs, dtype=np.float64)
        best_mu = np.zeros(n_locs, dtype=np.float64)

        for t0, t1 in windows:
            w_c = prefix_c[:, t1 + 1] - prefix_c[:, t0]
            w_ct = float(prefix_temporal_marginals[t1 + 1] - prefix_temporal_marginals[t0])
            if w_ct <= 0.0:
                continue

            cum_c = np.cumsum(w_c[knn_idx], axis=1)
            mu_mat = (cum_spatial_marginals * w_ct) / total_c

            llr_mat = stp_llr(cum_c[:, k_slice], mu_mat[:, k_slice], total_c, tail=self.tail)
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
                best_c[idx_imp] = cum_c[idx_imp, k_imp]
                best_mu[idx_imp] = mu_mat[idx_imp, k_imp]

        candidates: list[tuple[float, int, int, int, int, float, float]] = []
        for i in range(n_locs):
            if best_llr[i] > 0.0:
                candidates.append(
                    (
                        float(best_llr[i]),
                        int(i),
                        int(best_k[i]),
                        int(best_t0[i]),
                        int(best_t1[i]),
                        float(best_c[i]),
                        float(best_mu[i]),
                    )
                )
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates

    def _scan_max_llr(
        self,
        prefix_c: np.ndarray,
        cum_spatial_marginals: np.ndarray,
        prefix_temporal_marginals: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        total_c: float,
    ) -> float:
        """Compute maximum STP LLR across all candidate cylinders."""
        k_max = knn_idx.shape[1]
        k_slice = slice(self.min_spatial_k - 1, k_max)
        cum_spatial_sliced = cum_spatial_marginals[:, k_slice]

        max_llr = 0.0
        for t0, t1 in windows:
            w_ct = float(prefix_temporal_marginals[t1 + 1] - prefix_temporal_marginals[t0])
            if w_ct <= 0.0:
                continue
            w_c = prefix_c[:, t1 + 1] - prefix_c[:, t0]
            cum_c = np.cumsum(w_c[knn_idx], axis=1)[:, k_slice]
            mu_mat = (cum_spatial_sliced * w_ct) / total_c
            llr_mat = stp_llr(cum_c, mu_mat, total_c, tail=self.tail)
            win_max = float(np.max(llr_mat))
            if win_max > max_llr:
                max_llr = win_max
        return max_llr

    def fit(
        self,
        coords: np.ndarray,
        cases: np.ndarray,
        location_ids: Sequence[Any] | None = None,
        time_labels: Sequence[Any] | None = None,
        crs: str | None = None,
    ) -> ScanResult:
        """Fit the denominator-free Space-Time Permutation scan model.

        Parameters
        ----------
        coords : ndarray of shape (N, 2)
            Planar (x, y) spatial coordinates for N locations.
        cases : ndarray of shape (N, T)
            Non-negative integer case counts for N locations over T >= 2 time steps.
        location_ids : sequence of length N, optional
            Identifiers for each spatial location.
        time_labels : sequence of length T, optional
            Labels for each time step.
        crs : str, optional
            Coordinate reference system identifier.
        """
        coords_arr = np.asarray(coords, dtype=np.float64)
        cases_arr = np.asarray(cases, dtype=np.int64)
        if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2); got {coords_arr.shape}")
        if cases_arr.ndim != 2 or cases_arr.shape[0] != coords_arr.shape[0]:
            raise ValueError(
                f"cases must have shape (N, T) matching coords N={coords_arr.shape[0]}; "
                f"got {cases_arr.shape}"
            )
        if cases_arr.shape[1] < 2:
            raise ValueError("SpaceTimePermutationScan requires at least T >= 2 time steps.")
        if np.any(cases_arr < 0):
            raise ValueError("cases must be non-negative integers.")

        n_locs, n_times = cases_arr.shape
        total_c = int(np.sum(cases_arr))
        if total_c <= 0:
            raise ValueError("Total observed cases must be strictly positive.")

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
            else (n_times - 1 if self.mode == "prospective" else max(1, n_times // 2))
        )
        max_t = max(self.min_temporal_window, min(max_t, n_times))

        knn_idx, knn_dist = _build_knn(coords_arr, k_max)
        windows = _build_time_windows(n_times, self.mode, self.min_temporal_window, max_t)

        # Exact spatial and temporal marginals (invariant under fixed-marginal permutation)
        spatial_marginals = np.sum(cases_arr, axis=1, dtype=np.float64)
        temporal_marginals = np.sum(cases_arr, axis=0, dtype=np.float64)
        cum_spatial_marginals = np.cumsum(spatial_marginals[knn_idx], axis=1)
        prefix_temporal_marginals = np.zeros(n_times + 1, dtype=np.float64)
        np.cumsum(temporal_marginals, out=prefix_temporal_marginals[1:])

        prefix_c = _prefix_sums_time(cases_arr.astype(np.float64))
        candidates = self._scan_observed(
            prefix_c,
            cum_spatial_marginals,
            prefix_temporal_marginals,
            knn_idx,
            windows,
            float(total_c),
        )

        # Fixed-marginal Monte Carlo permutation test:
        # Hold each case's spatial location fixed and randomly permute timestamps.
        null_max_llrs = np.zeros(self.n_simulations, dtype=np.float64)
        if self.n_simulations > 0:
            rng = np.random.default_rng(self.seed)
            flat_counts = cases_arr.ravel()
            cell_indices = np.repeat(np.arange(n_locs * n_times, dtype=np.int64), flat_counts)
            case_locs = cell_indices // n_times
            case_times = cell_indices % n_times
            loc_offsets = case_locs * n_times

            for sim in range(self.n_simulations):
                perm_times = rng.permutation(case_times)
                sim_counts = np.bincount(
                    loc_offsets + perm_times, minlength=n_locs * n_times
                ).reshape(n_locs, n_times)
                sim_prefix_c = _prefix_sums_time(sim_counts.astype(np.float64))
                null_max_llrs[sim] = self._scan_max_llr(
                    sim_prefix_c,
                    cum_spatial_marginals,
                    prefix_temporal_marginals,
                    knn_idx,
                    windows,
                    float(total_c),
                )

        gumbel: GumbelInference | None = None
        if self.n_simulations >= 2:
            gumbel = GumbelInference(method=self.gumbel_method).fit(null_max_llrs)

        clusters: list[ClusterResult] = []
        used_members: set[int] = set()
        max_clusters = 1 + max(0, self.max_secondary_clusters)

        for llr_val, center_idx, k_pos, t0, t1, obs_c, exp_mu in candidates:
            members = [int(m) for m in knn_idx[center_idx, : k_pos + 1]]
            if not self.allow_overlap and used_members.intersection(members):
                continue

            p_mc = (
                float((1 + np.sum(null_max_llrs >= llr_val)) / (self.n_simulations + 1))
                if self.n_simulations > 0
                else float("nan")
            )
            p_gumbel = float(gumbel.p_value(llr_val)) if gumbel is not None else None
            rr = compute_relative_risk(obs_c, exp_mu, float(total_c))
            n_obs = len(members) * (t1 - t0 + 1)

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
                    observed=obs_c,
                    expected=exp_mu,
                    relative_risk=rr,
                    n_observations=n_obs,
                    llr=llr_val,
                    p_value_mc=p_mc,
                    p_value_gumbel=p_gumbel,
                )
            )
            used_members.update(members)
            if len(clusters) >= max_clusters:
                break

        return ScanResult(
            model="space_time_permutation",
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
                "total_cases": float(total_c),
                "k_max": k_max,
                "max_temporal_window": max_t,
                "n_temporal_windows": int(windows.shape[0]),
            },
        )
