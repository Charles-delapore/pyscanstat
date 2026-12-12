"""Space-Time Poisson Cylindrical Scan Statistic (Kulldorff 1997, 2001).

Supports both retrospective and prospective (anchored to the latest time step)
cylindrical scans using spatial k-NN ordering + temporal prefix sums
(O(N * K * T_win) per scan, where T_win = T_max in prospective mode),
exact Monte Carlo p-values, Abrams-Kleinman-Kulldorff (2010) Gumbel p-values,
relative risk (RR), non-overlapping secondary cluster extraction, and an
optional Numba JIT acceleration hook with automatic vectorized NumPy fallback.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .likelihood import (
    GumbelInference,
    TailType,
    compute_relative_risk,
    poisson_llr,
)
from .types import ClusterResult, ScanResult

ModeType = Literal["retrospective", "prospective"]

try:
    from numba import njit as _njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional dependency
    HAS_NUMBA = False
    _njit = None


if HAS_NUMBA:  # pragma: no cover - exercised when numba is installed

    @_njit(cache=True)
    def _numba_poisson_max_llr(
        prefix_c: np.ndarray,
        prefix_e: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        min_k: int,
        total_c: float,
        tail_code: int,
    ) -> float:
        """Fast O(N * K * W) Numba kernel computing max Poisson LLR."""
        n_locs, k_max = knn_idx.shape
        n_wins = windows.shape[0]
        best_llr = 0.0

        for w in range(n_wins):
            t0 = windows[w, 0]
            t1 = windows[w, 1] + 1
            for i in range(n_locs):
                cum_c = 0.0
                cum_e = 0.0
                for k in range(k_max):
                    idx = knn_idx[i, k]
                    cum_c += prefix_c[idx, t1] - prefix_c[idx, t0]
                    cum_e += prefix_e[idx, t1] - prefix_e[idx, t0]
                    if k + 1 < min_k:
                        continue
                    if cum_e <= 0.0 or cum_e >= total_c:
                        continue
                    if tail_code == 1 and cum_c <= cum_e:
                        continue
                    if tail_code == -1 and cum_c >= cum_e:
                        continue
                    c_out = total_c - cum_c
                    e_out = total_c - cum_e
                    llr = 0.0
                    if cum_c > 0.0:
                        llr += cum_c * math.log(cum_c / cum_e)
                    if c_out > 0.0:
                        llr += c_out * math.log(c_out / e_out)
                    if llr > best_llr:
                        best_llr = llr
        return best_llr


def _build_time_windows(
    n_times: int,
    mode: ModeType,
    min_temporal_window: int,
    max_temporal_window: int,
) -> np.ndarray:
    """Return an (W, 2) int64 array of inclusive (t_start, t_end) windows."""
    windows: list[tuple[int, int]] = []
    if mode == "prospective":
        t_end = n_times - 1
        for length in range(min_temporal_window, max_temporal_window + 1):
            t_start = t_end - length + 1
            if t_start >= 0:
                windows.append((t_start, t_end))
    elif mode == "retrospective":
        for t_start in range(n_times):
            max_end = min(n_times - 1, t_start + max_temporal_window - 1)
            min_end = t_start + min_temporal_window - 1
            for t_end in range(min_end, max_end + 1):
                windows.append((t_start, t_end))
    else:
        raise ValueError(f"mode must be 'retrospective' or 'prospective'; got {mode!r}")

    if not windows:
        raise ValueError(
            f"No valid temporal windows for n_times={n_times}, "
            f"min_temporal_window={min_temporal_window}, "
            f"max_temporal_window={max_temporal_window}."
        )
    return np.asarray(windows, dtype=np.int64)


def _build_knn(coords: np.ndarray, k_max: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact spatial k-NN index and Euclidean distance matrices of shape (N, K)."""
    tree = cKDTree(coords)
    dists, idxs = tree.query(coords, k=k_max)
    if k_max == 1:
        dists = dists[:, np.newaxis]
        idxs = idxs[:, np.newaxis]
    return np.asarray(idxs, dtype=np.int64), np.asarray(dists, dtype=np.float64)


def _prefix_sums_time(arr: np.ndarray) -> np.ndarray:
    """Compute temporal prefix sums of shape (N, T + 1) along axis=1."""
    n_locs, n_times = arr.shape
    out = np.zeros((n_locs, n_times + 1), dtype=np.float64)
    np.cumsum(arr, axis=1, out=out[:, 1:])
    return out


class SpaceTimePoissonScan:
    """Retrospective and prospective Space-Time Poisson cylindrical scan statistic.

    Parameters
    ----------
    mode : {'retrospective', 'prospective'}, default 'retrospective'
        'retrospective' scans all valid time intervals [t_start, t_end].
        'prospective' anchors every cylinder to the latest time step (t_end = T - 1).
    tail : {'high', 'low', 'both'}, default 'high'
        Test for excess ('high'), depressed ('low'), or both-sided ('both') rates.
    max_spatial_frac : float, default 0.5
        Maximum fraction of spatial locations allowed in a single cylinder.
    max_spatial_k : int or None, default None
        Explicit cap on k-nearest neighbors per center. Overrides ``max_spatial_frac``
        if provided.
    min_spatial_k : int, default 1
        Minimum number of locations in a candidate cylinder.
    min_temporal_window : int, default 1
        Minimum temporal duration (number of time steps) in a cylinder.
    max_temporal_window : int or None, default None
        Maximum temporal duration (number of time steps). Defaults to
        ``max(1, T // 2)`` in retrospective mode and ``T`` in prospective mode.
    n_simulations : int, default 99
        Number of Monte Carlo replicates under H0 (conditioned on total cases C).
    gumbel_method : {'moments', 'mle'}, default 'moments'
        Fitting method for semi-parametric Gumbel p-values.
    max_secondary_clusters : int, default 5
        Maximum number of secondary clusters to report in addition to the primary cluster.
    allow_overlap : bool, default False
        If False, secondary clusters are constrained to be spatially disjoint from
        all higher-ranked clusters (standard SaTScan non-overlapping rule).
    use_numba : bool, default True
        Use optional Numba JIT kernel when ``numba`` is installed; automatically
        falls back to pure vectorized NumPy otherwise.
    seed : int or None, default None
        Random seed for reproducible Monte Carlo inference.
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
        use_numba: bool = True,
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
        self.use_numba = use_numba
        self.seed = seed

    def _scan_observed(
        self,
        prefix_c: np.ndarray,
        prefix_e: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        total_c: float,
    ) -> list[tuple[float, int, int, int, int, float, float]]:
        """Scan observed data and return best candidate cylinder per spatial center."""
        n_locs, k_max = knn_idx.shape
        k_slice = slice(self.min_spatial_k - 1, k_max)

        best_llr = np.full(n_locs, -1.0, dtype=np.float64)
        best_k = np.zeros(n_locs, dtype=np.int64)
        best_t0 = np.zeros(n_locs, dtype=np.int64)
        best_t1 = np.zeros(n_locs, dtype=np.int64)
        best_c = np.zeros(n_locs, dtype=np.float64)
        best_e = np.zeros(n_locs, dtype=np.float64)

        for t0, t1 in windows:
            w_c = prefix_c[:, t1 + 1] - prefix_c[:, t0]
            w_e = prefix_e[:, t1 + 1] - prefix_e[:, t0]
            cum_c = np.cumsum(w_c[knn_idx], axis=1)
            cum_e = np.cumsum(w_e[knn_idx], axis=1)

            llr_mat = poisson_llr(cum_c[:, k_slice], cum_e[:, k_slice], total_c, tail=self.tail)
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
                best_e[idx_imp] = cum_e[idx_imp, k_imp]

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
                        float(best_e[i]),
                    )
                )
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates

    def _scan_max_llr(
        self,
        prefix_c: np.ndarray,
        prefix_e: np.ndarray,
        knn_idx: np.ndarray,
        windows: np.ndarray,
        total_c: float,
    ) -> float:
        """Compute maximum Poisson LLR across all candidate cylinders."""
        if self.use_numba and HAS_NUMBA:  # pragma: no cover
            tail_code = 1 if self.tail == "high" else (-1 if self.tail == "low" else 0)
            return float(
                _numba_poisson_max_llr(
                    prefix_c,
                    prefix_e,
                    knn_idx,
                    windows,
                    self.min_spatial_k,
                    total_c,
                    tail_code,
                )
            )

        k_max = knn_idx.shape[1]
        k_slice = slice(self.min_spatial_k - 1, k_max)
        max_llr = 0.0
        for t0, t1 in windows:
            w_c = prefix_c[:, t1 + 1] - prefix_c[:, t0]
            w_e = prefix_e[:, t1 + 1] - prefix_e[:, t0]
            cum_c = np.cumsum(w_c[knn_idx], axis=1)[:, k_slice]
            cum_e = np.cumsum(w_e[knn_idx], axis=1)[:, k_slice]
            llr_mat = poisson_llr(cum_c, cum_e, total_c, tail=self.tail)
            win_max = float(np.max(llr_mat))
            if win_max > max_llr:
                max_llr = win_max
        return max_llr

    def fit(
        self,
        coords: np.ndarray,
        cases: np.ndarray,
        expected: np.ndarray | None = None,
        location_ids: Sequence[Any] | None = None,
        time_labels: Sequence[Any] | None = None,
        crs: str | None = None,
    ) -> ScanResult:
        """Fit the Space-Time Poisson cylindrical scan model.

        Parameters
        ----------
        coords : ndarray of shape (N, 2)
            Planar (x, y) spatial coordinates for each location.
        cases : ndarray of shape (N, T)
            Non-negative observed case counts for N locations over T time steps.
        expected : ndarray of shape (N, T) or (N,), optional
            Baseline expected counts or population-at-risk weights. Automatically
            rescaled so total expected cases equal total observed cases C.
            If None, uniform expectation across space-time is assumed.
        location_ids : sequence of length N, optional
            Identifiers for each spatial location. Defaults to 0..N-1.
        time_labels : sequence of length T, optional
            Labels for each time step. Defaults to 0..T-1.
        crs : str, optional
            Coordinate reference system identifier (e.g. 'EPSG:3857').
        """
        coords_arr = np.asarray(coords, dtype=np.float64)
        cases_arr = np.asarray(cases, dtype=np.float64)
        if cases_arr.ndim == 1:
            cases_arr = cases_arr[:, np.newaxis]
        if coords_arr.ndim != 2 or coords_arr.shape[1] != 2:
            raise ValueError(f"coords must have shape (N, 2); got {coords_arr.shape}")
        if cases_arr.ndim != 2 or cases_arr.shape[0] != coords_arr.shape[0]:
            raise ValueError(
                f"cases must have shape (N, T) matching coords N={coords_arr.shape[0]}; "
                f"got {cases_arr.shape}"
            )
        if np.any(cases_arr < 0.0):
            raise ValueError("cases must be non-negative.")

        n_locs, n_times = cases_arr.shape
        total_c = float(np.sum(cases_arr))
        if total_c <= 0.0:
            raise ValueError("Total observed cases must be strictly positive.")

        if expected is None:
            expected_arr = np.full((n_locs, n_times), total_c / (n_locs * n_times), dtype=np.float64)
        else:
            exp_in = np.asarray(expected, dtype=np.float64)
            if exp_in.ndim == 1:
                if exp_in.shape[0] != n_locs:
                    raise ValueError(f"1D expected must have length N={n_locs}; got {exp_in.shape}")
                exp_in = np.repeat(exp_in[:, np.newaxis], n_times, axis=1)
            elif exp_in.shape != (n_locs, n_times):
                raise ValueError(f"expected must have shape {(n_locs, n_times)}; got {exp_in.shape}")
            if np.any(exp_in < 0.0) or float(np.sum(exp_in)) <= 0.0:
                raise ValueError("expected must be non-negative with positive total sum.")
            expected_arr = exp_in * (total_c / float(np.sum(exp_in)))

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

        prefix_c = _prefix_sums_time(cases_arr)
        prefix_e = _prefix_sums_time(expected_arr)

        candidates = self._scan_observed(prefix_c, prefix_e, knn_idx, windows, total_c)

        # Monte Carlo null distribution conditioned on total cases C ~ Multinomial(C, E/C)
        null_max_llrs = np.zeros(self.n_simulations, dtype=np.float64)
        if self.n_simulations > 0:
            rng = np.random.default_rng(self.seed)
            probs = (expected_arr / total_c).ravel()
            probs = probs / np.sum(probs)
            c_int = int(round(total_c))
            for sim in range(self.n_simulations):
                sim_cases = rng.multinomial(c_int, probs).reshape(n_locs, n_times).astype(np.float64)
                sim_prefix_c = _prefix_sums_time(sim_cases)
                null_max_llrs[sim] = self._scan_max_llr(
                    sim_prefix_c, prefix_e, knn_idx, windows, float(c_int)
                )

        gumbel: GumbelInference | None = None
        if self.n_simulations >= 2:
            gumbel = GumbelInference(method=self.gumbel_method).fit(null_max_llrs)

        # Extract primary + non-overlapping secondary clusters
        clusters: list[ClusterResult] = []
        used_members: set[int] = set()
        max_clusters = 1 + max(0, self.max_secondary_clusters)

        for llr_val, center_idx, k_pos, t0, t1, obs_c, exp_e in candidates:
            members = [int(m) for m in knn_idx[center_idx, : k_pos + 1]]
            if not self.allow_overlap and used_members.intersection(members):
                continue

            p_mc = (
                float((1 + np.sum(null_max_llrs >= llr_val)) / (self.n_simulations + 1))
                if self.n_simulations > 0
                else float("nan")
            )
            p_gumbel = float(gumbel.p_value(llr_val)) if gumbel is not None else None
            rr = compute_relative_risk(obs_c, exp_e, total_c)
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
                    expected=exp_e,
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
            model="poisson",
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
                "total_cases": total_c,
                "k_max": k_max,
                "max_temporal_window": max_t,
                "n_temporal_windows": int(windows.shape[0]),
                "backend": "numba" if (self.use_numba and HAS_NUMBA) else "numpy",
            },
        )
