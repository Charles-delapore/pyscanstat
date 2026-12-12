"""Exact log-likelihood ratio (LLR) kernels and semi-parametric Gumbel inference.

Implements:
- Kulldorff (1997) Poisson scan LLR (high, low, two-tailed)
- Kulldorff et al. (2005) Space-Time Permutation LLR
- Kulldorff, Huang & Konty (2009) Normal/Gaussian continuous scan LLR
- Non-parametric Wilcoxon-Mann-Whitney rank scan LLR
- Abrams, Kleinman & Kulldorff (2010) semi-parametric Gumbel p-value approximation
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy import stats

TailType = Literal["high", "low", "both"]

_EULER_MASCHERONI = 0.5772156649015329


def _validate_tail(tail: str) -> None:
    if tail not in ("high", "low", "both"):
        raise ValueError(f"tail must be 'high', 'low', or 'both'; got {tail!r}")


def poisson_llr(
    c: float | np.ndarray,
    E: float | np.ndarray,
    C: float,
    tail: TailType = "high",
) -> float | np.ndarray:
    """Compute exact Kulldorff Poisson log-likelihood ratio (LLR).

    Parameters
    ----------
    c : float or ndarray
        Observed case count(s) inside the scanning cylinder.
    E : float or ndarray
        Expected case count(s) inside the scanning cylinder under H0,
        scaled such that total expected cases across the study region equals C.
    C : float
        Total observed case count across the entire space-time study domain.
    tail : {'high', 'low', 'both'}, default 'high'
        Direction of anomaly to test:
        - 'high': excess rate inside cylinder (c > E)
        - 'low': depressed rate inside cylinder (c < E)
        - 'both': either excess or depressed rate

    Returns
    -------
    float or ndarray
        Exact non-negative log-likelihood ratio(s).
    """
    _validate_tail(tail)
    is_scalar = np.isscalar(c) and np.isscalar(E)

    c_arr = np.asarray(c, dtype=np.float64)
    e_arr = np.asarray(E, dtype=np.float64)
    c_arr, e_arr = np.broadcast_arrays(c_arr, e_arr)

    if C <= 0.0:
        out = np.zeros_like(c_arr, dtype=np.float64)
        return float(out) if is_scalar else out

    c_out = C - c_arr
    e_out = C - e_arr

    valid = (e_arr > 0.0) & (e_out > 0.0) & (c_arr >= 0.0) & (c_out >= 0.0)
    if tail == "high":
        valid = valid & (c_arr > e_arr)
    elif tail == "low":
        valid = valid & (c_arr < e_arr)

    llr = np.zeros_like(c_arr, dtype=np.float64)
    if np.any(valid):
        cv = c_arr[valid]
        ev = e_arr[valid]
        cov = c_out[valid]
        eov = e_out[valid]

        term_in = np.zeros_like(cv)
        pos_in = cv > 0.0
        term_in[pos_in] = cv[pos_in] * np.log(cv[pos_in] / ev[pos_in])

        term_out = np.zeros_like(cov)
        pos_out = cov > 0.0
        term_out[pos_out] = cov[pos_out] * np.log(cov[pos_out] / eov[pos_out])

        llr_valid = term_in + term_out
        llr[valid] = np.maximum(llr_valid, 0.0)

    if is_scalar:
        return float(llr.item())
    return llr


def stp_llr(
    c: float | np.ndarray,
    mu: float | np.ndarray,
    C: float,
    tail: TailType = "high",
) -> float | np.ndarray:
    """Compute Kulldorff et al. (2005) Space-Time Permutation LLR.

    Uses the Poisson generalized likelihood ratio approximation to the
    hypergeometric permutation likelihood with exact marginal expectation
    ``mu_z = (1 / C) * sum_{(i,t) in Z} c_i * c_t``.
    """
    return poisson_llr(c=c, E=mu, C=C, tail=tail)


def normal_llr(
    n_in: int | float | np.ndarray,
    sum_in: float | np.ndarray,
    n_total: int | float,
    sum_total: float,
    sum_sq_total: float,
    sum_sq_in: float | np.ndarray | None = None,
    tail: TailType = "high",
) -> float | np.ndarray:
    """Compute exact Kulldorff, Huang & Konty (2009) Normal/Gaussian scan LLR.

    Tests H0: all observations share common mean and variance, versus
    H1: observations inside cylinder Z have mean mu_in and outside have mean mu_out
    with common variance sigma_Z^2.

    The exact profile log-likelihood ratio is:
        LLR(Z) = (N / 2) * ln(SST / SSE_Z)
    where SST = sum_sq_total - sum_total^2 / N, and
    SSE_Z = sum_sq_total - sum_in^2 / n_in - sum_out^2 / n_out.
    """
    _validate_tail(tail)
    _ = sum_sq_in  # Kept for API parity; exact common-variance SSE_Z depends only on totals and sum_in.
    is_scalar = np.isscalar(n_in) and np.isscalar(sum_in)

    n_arr = np.asarray(n_in, dtype=np.float64)
    s_arr = np.asarray(sum_in, dtype=np.float64)
    n_arr, s_arr = np.broadcast_arrays(n_arr, s_arr)

    N = float(n_total)
    if N <= 2.0:
        out = np.zeros_like(n_arr, dtype=np.float64)
        return float(out) if is_scalar else out

    sst = float(sum_sq_total) - (float(sum_total) ** 2) / N
    if sst <= 0.0:
        out = np.zeros_like(n_arr, dtype=np.float64)
        return float(out) if is_scalar else out

    n_out = N - n_arr
    s_out = float(sum_total) - s_arr

    valid = (n_arr > 0.0) & (n_out > 0.0)
    llr = np.zeros_like(n_arr, dtype=np.float64)

    if np.any(valid):
        nv = n_arr[valid]
        sv = s_arr[valid]
        nov = n_out[valid]
        sov = s_out[valid]

        mean_in = sv / nv
        mean_out = sov / nov

        if tail == "high":
            dir_mask = mean_in > mean_out
        elif tail == "low":
            dir_mask = mean_in < mean_out
        else:
            dir_mask = np.ones_like(mean_in, dtype=bool)

        sse = float(sum_sq_total) - (sv * sv) / nv - (sov * sov) / nov
        # Guard against zero-variance degenerate partitions while staying finite.
        floor_sse = max(sst * 1e-15, 1e-300)
        sse_safe = np.maximum(sse, floor_sse)

        llr_valid = np.where(dir_mask & (sse_safe < sst), 0.5 * N * np.log(sst / sse_safe), 0.0)
        llr[valid] = np.maximum(llr_valid, 0.0)

    if is_scalar:
        return float(llr.item())
    return llr


def rank_scan_llr(
    n_in: int | float | np.ndarray,
    rank_sum_in: float | np.ndarray,
    n_total: int | float,
    tie_correction: float = 0.0,
    tail: TailType = "high",
) -> float | np.ndarray:
    """Compute non-parametric Wilcoxon-Mann-Whitney rank scan statistic.

    Given mid-ranks in {1, ..., N}, evaluates the standardized rank-sum
    statistic mapped to an LLR-compatible non-negative scale ``0.5 * Z^2``.

    Parameters
    ----------
    n_in : int, float, or ndarray
        Number of valid observations inside cylinder Z.
    rank_sum_in : float or ndarray
        Sum of mid-ranks inside cylinder Z.
    n_total : int or float
        Total number of valid observations N across space-time.
    tie_correction : float, default 0.0
        Tie correction term ``sum(t_k^3 - t_k) / (N * (N - 1))`` subtracted from ``N + 1``
        in the Wilcoxon variance formula.
    tail : {'high', 'low', 'both'}, default 'high'
        Direction of anomaly to test.
    """
    _validate_tail(tail)
    is_scalar = np.isscalar(n_in) and np.isscalar(rank_sum_in)

    n_arr = np.asarray(n_in, dtype=np.float64)
    r_arr = np.asarray(rank_sum_in, dtype=np.float64)
    n_arr, r_arr = np.broadcast_arrays(n_arr, r_arr)

    N = float(n_total)
    n_out = N - n_arr
    var_scale = (N + 1.0 - float(tie_correction)) / 12.0

    valid = (n_arr > 0.0) & (n_out > 0.0) & (var_scale > 0.0)
    stat = np.zeros_like(n_arr, dtype=np.float64)

    if np.any(valid):
        nv = n_arr[valid]
        rv = r_arr[valid]
        nov = n_out[valid]

        expected_u = nv * (N + 1.0) * 0.5
        var_u = nv * nov * var_scale
        z = (rv - expected_u) / np.sqrt(np.maximum(var_u, 1e-300))

        if tail == "high":
            dir_mask = z > 0.0
        elif tail == "low":
            dir_mask = z < 0.0
        else:
            dir_mask = np.ones_like(z, dtype=bool)

        stat[valid] = np.where(dir_mask, 0.5 * z * z, 0.0)

    if is_scalar:
        return float(stat.item())
    return stat


def compute_relative_risk(c: float, E: float, C: float) -> float:
    """Compute Kulldorff relative risk ``(c / E) / ((C - c) / (C - E))``."""
    if E <= 0.0 or C <= 0.0:
        return float("nan")
    rate_in = c / E
    e_out = C - E
    c_out = C - c
    if e_out <= 0.0:
        return float("nan")
    if c_out <= 0.0:
        return float("inf") if rate_in > 0.0 else 1.0
    rate_out = c_out / e_out
    return float(rate_in / rate_out)


class GumbelInference:
    """Semi-parametric Gumbel p-value approximation for scan statistics.

    Implements Abrams, Kleinman & Kulldorff (2010), "Gumbel based p-value
    approximations for spatial scan statistics", International Journal of
    Health Geographics 9:61.
    """

    def __init__(self, method: Literal["moments", "mle"] = "moments") -> None:
        if method not in ("moments", "mle"):
            raise ValueError(f"method must be 'moments' or 'mle'; got {method!r}")
        self.method = method
        self.loc: float | None = None
        self.scale: float | None = None
        self.n_samples: int = 0

    def fit(self, null_maxima: np.ndarray) -> "GumbelInference":
        """Fit a right-skewed Gumbel distribution to Monte Carlo null maxima."""
        samples = np.asarray(null_maxima, dtype=np.float64)
        samples = samples[np.isfinite(samples)]
        if samples.size < 2:
            raise ValueError("GumbelInference.fit requires at least 2 finite null maxima.")

        self.n_samples = int(samples.size)
        std = float(np.std(samples, ddof=1))
        mean = float(np.mean(samples))

        if std <= 1e-12:
            self.loc = mean
            self.scale = 1e-12
            return self

        if self.method == "moments":
            scale = (np.sqrt(6.0) / np.pi) * std
            loc = mean - _EULER_MASCHERONI * scale
            self.loc = float(loc)
            self.scale = float(max(scale, 1e-12))
        else:
            loc, scale = stats.gumbel_r.fit(samples)
            self.loc = float(loc)
            self.scale = float(max(scale, 1e-12))

        return self

    def p_value(self, observed_llr: float | np.ndarray) -> float | np.ndarray:
        """Compute upper-tail Gumbel p-value ``P(M >= observed_llr)``."""
        if self.loc is None or self.scale is None:
            raise RuntimeError("GumbelInference must be fitted before calling p_value().")

        is_scalar = np.isscalar(observed_llr)
        x = np.asarray(observed_llr, dtype=np.float64)
        z = (x - self.loc) / self.scale

        # Numerically stable survival function: 1 - exp(-exp(-z)) = -expm1(-exp(-z)).
        # For large z, exp(-z) -> 0 and -expm1(-exp(-z)) ~ exp(-z) with full precision.
        with np.errstate(over="ignore", under="ignore"):
            exp_neg_z = np.exp(-np.clip(z, -700.0, 700.0))
            p = -np.expm1(-exp_neg_z)
        p = np.clip(p, 0.0, 1.0)

        if is_scalar:
            return float(p.item())
        return p

    def critical_value(self, alpha: float = 0.05) -> float:
        """Return the upper-tail critical LLR threshold at significance level alpha."""
        if self.loc is None or self.scale is None:
            raise RuntimeError("GumbelInference must be fitted before calling critical_value().")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1); got {alpha}")
        return float(self.loc - self.scale * np.log(-np.log(1.0 - alpha)))

    @property
    def params(self) -> dict[str, float | str | int]:
        """Return fitted Gumbel distribution parameters."""
        if self.loc is None or self.scale is None:
            raise RuntimeError("GumbelInference is not fitted.")
        return {
            "loc": float(self.loc),
            "scale": float(self.scale),
            "method": self.method,
            "n_samples": int(self.n_samples),
        }
