# pyscanstat

**Pure-CPU Spatiotemporal Scan Statistics Engine for Python**

`pyscanstat` is an MIT-licensed, pure-Python/NumPy/SciPy spatiotemporal scan statistics engine built for modern geospatial data workflows (GeoParquet, DuckDB Spatial, Xarray, and 64D remote-sensing embedding drift surfaces).

While the canonical reference implementation **SaTScan** is a mature C/C++ tool distributed under a non-OSI custom share-alike license, Python geospatial analysts have lacked a lightweight, permissive, cloud-native engine that runs directly in-process over GeoPandas, PyArrow, DuckDB Spatial, and Xarray arrays without external CLI wrappers. `pyscanstat` fills that gap with exact Kulldorff likelihood kernels, $O(N \cdot K \cdot T_{\max})$ spatial k-NN + temporal prefix-sum cylindrical scanning, semi-parametric Gumbel p-values, and native support for multimodal continuous fields.

## Core Models & Capabilities

| Module | Class / Functions | Statistical Model & Purpose |
|---|---|---|
| `pyscanstat.likelihood` | `poisson_llr`, `stp_llr`, `normal_llr`, `rank_scan_llr`, `GumbelInference` | Exact Kulldorff Poisson, Space-Time Permutation, Normal/Gaussian, and Wilcoxon-Mann-Whitney rank scan LLRs + Abrams, Kleinman & Kulldorff (2010) Gumbel p-value approximation. |
| `pyscanstat.poisson` | `SpaceTimePoissonScan` | Retrospective and prospective (anchored to latest time step) cylindrical Poisson scans with spatial k-NN ordering, temporal prefix sums, relative risk (RR), non-overlapping secondary clusters, and optional Numba JIT acceleration. |
| `pyscanstat.permutation` | `SpaceTimePermutationScan` | Denominator-free Kulldorff et al. (2005) Space-Time Permutation scan with exact marginal expectation $\mu_Z = \frac{1}{C} \sum_{(i,t) \in Z} c_i c_t$ and fixed-marginal Monte Carlo permutation testing. |
| `pyscanstat.continuous` | `ContinuousMultimodalScan`, `dequantize_alphaearth`, `cosine_drift` | Exact Gaussian (Kulldorff, Huang & Konty 2009) and non-parametric rank spatiotemporal scans for continuous surfaces and unit-sphere embedding cosine drift, including AlphaEarth Foundations int8 dequantization (`((val / 127.5) ** 2) * sign(val)`) with `-128` NoData masking. |
| `pyscanstat.io` | `from_geoparquet`, `from_duckdb`, `from_xarray`, `ScanResult.to_geodataframe`, `ScanResult.to_audit_json` | Cloud-native GeoParquet, DuckDB Spatial (automatically emitting `LOAD spatial; SET geometry_always_xy = true;`), and Xarray adapters plus deterministic GeoDataFrame and audit JSON exports. |

## Installation

```bash
pip install pyscanstat
```

Optional accelerators and cloud-native connectors:

```bash
pip install "pyscanstat[numba]"   # Optional JIT acceleration for Poisson Monte Carlo loops
pip install "pyscanstat[duckdb]"  # DuckDB Spatial SQL ingestion
pip install "pyscanstat[xarray]"  # Xarray NetCDF/Zarr datacube ingestion
pip install "pyscanstat[all]"     # All optional extras
```

## Quick Start

### 1. Prospective Space-Time Poisson Scan

```python
import numpy as np
from pyscanstat import SpaceTimePoissonScan

rng = np.random.default_rng(42)
coords = rng.uniform(0, 100, size=(200, 2))
cases = rng.poisson(2.0, size=(200, 26))

model = SpaceTimePoissonScan(
    mode="prospective",
    max_spatial_k=25,
    max_temporal_window=8,
    n_simulations=99,
    seed=42,
)
result = model.fit(coords=coords, cases=cases)
gdf = result.to_geodataframe(crs="EPSG:3857")
audit_json = result.to_audit_json()
```

### 2. Denominator-Free Space-Time Permutation Scan

```python
from pyscanstat import SpaceTimePermutationScan

stp = SpaceTimePermutationScan(
    mode="retrospective",
    max_spatial_k=20,
    max_temporal_window=6,
    n_simulations=99,
    seed=42,
)
result = stp.fit(coords=coords, cases=cases)
```

### 3. Multimodal 64D Embedding Drift & AlphaEarth Dequantization

```python
from pyscanstat import (
    ContinuousMultimodalScan,
    cosine_drift,
    dequantize_alphaearth,
)

emb_t0 = dequantize_alphaearth(raw_int8_t0)  # -128 masked to NaN
emb_t1 = dequantize_alphaearth(raw_int8_t1)
drift = cosine_drift(emb_t0, emb_t1)

scan = ContinuousMultimodalScan(statistic="normal", mode="retrospective", n_simulations=99, seed=42)
result = scan.fit(coords=coords, values=drift)
```

## Verification & Benchmarks

Run the zero-external-dependency unit test suite (compatible with both `unittest` and `pytest`):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Run the pure-CPU runtime and peak-memory (`tracemalloc`) micro-benchmarks:

```bash
PYTHONPATH=src python3 benchmarks/bench_spacetime_scan.py
```

## References

- Kulldorff, M. (1997). A spatial scan statistic. *Communications in Statistics – Theory and Methods*, 26(6), 1481–1496.
- Kulldorff, M. (2001). Prospective time periodic geographical disease surveillance using a scan statistic. *Journal of the Royal Statistical Society: Series A*, 164(1), 61–72.
- Kulldorff, M., Heffernan, R., Hartman, J., Assunção, R., & Mostashari, F. (2005). A space-time permutation scan statistic for disease outbreak detection. *PLoS Medicine*, 2(3), e59.
- Kulldorff, M., Huang, L., & Konty, K. (2009). A scan statistic for continuous data based on the normal probability model. *International Journal of Health Geographics*, 8, 58.
- Abrams, A. M., Kleinman, K., & Kulldorff, M. (2010). Gumbel based p-value approximations for spatial scan statistics. *International Journal of Health Geographics*, 9, 61.

## License

MIT License — maintained by `@Charles-delapore`.
