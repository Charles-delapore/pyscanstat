# Changelog

All notable changes to `pyscanstat` are documented in this file.

## [1.0.0]

### Added
- `pyscanstat.likelihood`: Exact Kulldorff Poisson LLR (`high`/`low`/`both`), Space-Time Permutation LLR, Normal/Gaussian continuous LLR, non-parametric Wilcoxon-Mann-Whitney rank scan LLR, relative risk helper, and `GumbelInference` (Abrams, Kleinman & Kulldorff 2010).
- `pyscanstat.poisson`: `SpaceTimePoissonScan` supporting `retrospective` and `prospective` cylindrical scans via spatial k-NN ordering + temporal prefix sums, Monte Carlo + Gumbel p-values, non-overlapping secondary cluster extraction, and optional Numba JIT acceleration with automatic NumPy fallback.
- `pyscanstat.permutation`: Denominator-free `SpaceTimePermutationScan` (Kulldorff et al. 2005) with exact marginal expectation `mu_z` and fixed-marginal Monte Carlo permutation testing.
- `pyscanstat.continuous`: `ContinuousMultimodalScan` (`normal` and `rank` statistics) with automatic NaN/NoData masking, `dequantize_alphaearth` (`((val / 127.5) ** 2) * sign(val)` with `-128` NoData masking), and `cosine_drift` for unit-sphere embedding drift surfaces.
- `pyscanstat.io`: `from_geoparquet`, `from_duckdb` (emitting `LOAD spatial; SET geometry_always_xy = true;`), `from_xarray`, `ScanResult.to_geodataframe()`, and `ScanResult.to_audit_json()`.
- Full `unittest` / `pytest`-compatible test suite (`tests/test_pyscanstat.py`) and pure-CPU runtime + `tracemalloc` micro-benchmark suite (`benchmarks/bench_spacetime_scan.py`).
- GitHub Actions CI matrix across Python 3.11–3.13 and optional `numba`, `duckdb`, `xarray` extras.
