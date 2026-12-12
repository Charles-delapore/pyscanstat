"""Pure-CPU runtime and peak-memory (tracemalloc) micro-benchmarks for pyscanstat.

Measures wall-clock execution time and peak Python heap allocation across
representative spatiotemporal panel sizes (200x26 and 500x52 with 99 Monte Carlo
replicates) and prints both a Markdown summary table and a structured JSON block.
"""

from __future__ import annotations

import json
import platform
import time
import tracemalloc
from typing import Any

import numpy as np

import pyscanstat
from pyscanstat import (
    ContinuousMultimodalScan,
    SpaceTimePermutationScan,
    SpaceTimePoissonScan,
)


def _make_synthetic_panel(
    n_locs: int, n_times: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 100.0, size=(n_locs, 2))
    cases = rng.poisson(2.0, size=(n_locs, n_times))
    # Inject a localized outbreak near the center
    dists = np.linalg.norm(coords - np.array([50.0, 50.0]), axis=1)
    hotspot = np.argsort(dists)[:8]
    cases[hotspot, -4:] += rng.poisson(8.0, size=(8, 4))

    # Continuous drift surface
    drift = rng.normal(0.05, 0.02, size=(n_locs, n_times))
    drift[hotspot, -4:] += 0.45
    return coords, cases, drift


def _run_case(
    name: str,
    model_name: str,
    mode: str,
    n_locs: int,
    n_times: int,
    k_max: int,
    max_t: int,
    n_sims: int,
    fn,
) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()
    res = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    primary = res.primary_cluster
    return {
        "benchmark": name,
        "model": model_name,
        "mode": mode,
        "panel": f"{n_locs}x{n_times}",
        "k_max": k_max,
        "max_temporal_window": max_t,
        "n_simulations": n_sims,
        "runtime_sec": round(elapsed, 4),
        "peak_mem_mb": round(peak_bytes / (1024 * 1024), 3),
        "primary_llr": round(primary.llr, 4) if primary else 0.0,
        "primary_p_mc": round(primary.p_value_mc, 4) if primary else 1.0,
        "backend": res.metadata.get("backend", "numpy"),
    }


def main() -> None:
    results: list[dict[str, Any]] = []

    coords_200, cases_200, drift_200 = _make_synthetic_panel(200, 26, seed=10)
    coords_500, cases_500, drift_500 = _make_synthetic_panel(500, 52, seed=20)

    # 1. Poisson Prospective 200x26 (99 MC reps)
    results.append(
        _run_case(
            name="poisson_prospective_200x26",
            model_name="SpaceTimePoissonScan",
            mode="prospective",
            n_locs=200,
            n_times=26,
            k_max=25,
            max_t=8,
            n_sims=99,
            fn=lambda: SpaceTimePoissonScan(
                mode="prospective", max_spatial_k=25, max_temporal_window=8, n_simulations=99, seed=10
            ).fit(coords_200, cases_200),
        )
    )

    # 2. Poisson Retrospective 200x26 (99 MC reps)
    results.append(
        _run_case(
            name="poisson_retrospective_200x26",
            model_name="SpaceTimePoissonScan",
            mode="retrospective",
            n_locs=200,
            n_times=26,
            k_max=20,
            max_t=6,
            n_sims=99,
            fn=lambda: SpaceTimePoissonScan(
                mode="retrospective", max_spatial_k=20, max_temporal_window=6, n_simulations=99, seed=10
            ).fit(coords_200, cases_200),
        )
    )

    # 3. STP Prospective 200x26 (99 MC reps)
    results.append(
        _run_case(
            name="stp_prospective_200x26",
            model_name="SpaceTimePermutationScan",
            mode="prospective",
            n_locs=200,
            n_times=26,
            k_max=25,
            max_t=8,
            n_sims=99,
            fn=lambda: SpaceTimePermutationScan(
                mode="prospective", max_spatial_k=25, max_temporal_window=8, n_simulations=99, seed=10
            ).fit(coords_200, cases_200),
        )
    )

    # 4. Poisson Prospective 500x52 (99 MC reps)
    results.append(
        _run_case(
            name="poisson_prospective_500x52",
            model_name="SpaceTimePoissonScan",
            mode="prospective",
            n_locs=500,
            n_times=52,
            k_max=40,
            max_t=12,
            n_sims=99,
            fn=lambda: SpaceTimePoissonScan(
                mode="prospective", max_spatial_k=40, max_temporal_window=12, n_simulations=99, seed=20
            ).fit(coords_500, cases_500),
        )
    )

    # 5. STP Prospective 500x52 (99 MC reps)
    results.append(
        _run_case(
            name="stp_prospective_500x52",
            model_name="SpaceTimePermutationScan",
            mode="prospective",
            n_locs=500,
            n_times=52,
            k_max=40,
            max_t=12,
            n_sims=99,
            fn=lambda: SpaceTimePermutationScan(
                mode="prospective", max_spatial_k=40, max_temporal_window=12, n_simulations=99, seed=20
            ).fit(coords_500, cases_500),
        )
    )

    # 6. Continuous Gaussian Prospective 500x52 (99 MC reps)
    results.append(
        _run_case(
            name="continuous_normal_prospective_500x52",
            model_name="ContinuousMultimodalScan(normal)",
            mode="prospective",
            n_locs=500,
            n_times=52,
            k_max=40,
            max_t=12,
            n_sims=99,
            fn=lambda: ContinuousMultimodalScan(
                statistic="normal",
                mode="prospective",
                max_spatial_k=40,
                max_temporal_window=12,
                n_simulations=99,
                seed=20,
            ).fit(coords_500, drift_500),
        )
    )

    print(f"# pyscanstat v{pyscanstat.__version__} Pure-CPU Micro-Benchmarks")
    print(f"Python {platform.python_version()} | NumPy {np.__version__} | Numba active: {pyscanstat.HAS_NUMBA}")
    print()
    print("| Benchmark | Model | Mode | Panel | K | T_max | MC Reps | Runtime (s) | Peak Mem (MB) | Primary LLR | p_mc |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| `{r['benchmark']}` | {r['model']} | {r['mode']} | {r['panel']} | "
            f"{r['k_max']} | {r['max_temporal_window']} | {r['n_simulations']} | "
            f"{r['runtime_sec']:.4f} | {r['peak_mem_mb']:.3f} | {r['primary_llr']:.2f} | {r['primary_p_mc']:.4f} |"
        )
    print()
    print("```json")
    print(json.dumps({"pyscanstat_version": pyscanstat.__version__, "benchmarks": results}, indent=2))
    print("```")


if __name__ == "__main__":
    main()
