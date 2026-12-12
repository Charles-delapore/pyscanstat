"""Comprehensive unit tests for pyscanstat v1.0.0 (unittest & pytest compatible)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

import pyscanstat
from pyscanstat import (
    ContinuousMultimodalScan,
    GumbelInference,
    SpaceTimePermutationScan,
    SpaceTimePoissonScan,
    build_duckdb_spatial_preamble,
    compute_relative_risk,
    cosine_drift,
    dequantize_alphaearth,
    from_duckdb,
    from_geoparquet,
    normal_llr,
    poisson_llr,
    rank_scan_llr,
    stp_llr,
)


class TestLikelihoodKernels(unittest.TestCase):
    """Test exact analytical likelihood ratio kernels and Gumbel inference."""

    def test_poisson_llr_analytical_exact(self) -> None:
        # Exact Kulldorff (1997) Poisson LLR for c=35, E=20, C=200:
        # 35 * ln(35/20) + 165 * ln(165/180) = 5.229675374451...
        expected = 35.0 * math.log(35.0 / 20.0) + 165.0 * math.log(165.0 / 180.0)
        llr = poisson_llr(c=35, E=20, C=200, tail="high")
        self.assertAlmostEqual(llr, expected, places=6)
        self.assertAlmostEqual(llr, 5.229675374451, places=6)

        # High tail returns 0 when c <= E; low tail detects c < E; both detects both
        self.assertEqual(poisson_llr(c=15, E=20, C=200, tail="high"), 0.0)
        self.assertGreater(poisson_llr(c=15, E=20, C=200, tail="low"), 0.0)
        self.assertAlmostEqual(
            poisson_llr(c=15, E=20, C=200, tail="low"),
            poisson_llr(c=15, E=20, C=200, tail="both"),
            places=12,
        )

        # Relative risk sanity
        rr = compute_relative_risk(35.0, 20.0, 200.0)
        self.assertAlmostEqual(rr, (35.0 / 20.0) / (165.0 / 180.0), places=10)

    def test_stp_normal_and_rank_llr_sanity(self) -> None:
        # STP LLR matches Poisson LLR formula with marginal mu
        self.assertAlmostEqual(stp_llr(35, 20, 200), poisson_llr(35, 20, 200), places=12)

        # Normal LLR: two clearly separated groups
        x = np.array([10.0, 11.0, 9.0, 10.5, 1.0, 0.5, 1.5, 1.2, 0.8, 1.1])
        llr_hi = normal_llr(
            n_in=4,
            sum_in=float(x[:4].sum()),
            n_total=len(x),
            sum_total=float(x.sum()),
            sum_sq_total=float(np.sum(x**2)),
            tail="high",
        )
        self.assertGreater(llr_hi, 10.0)
        self.assertEqual(
            normal_llr(
                n_in=4,
                sum_in=float(x[:4].sum()),
                n_total=len(x),
                sum_total=float(x.sum()),
                sum_sq_total=float(np.sum(x**2)),
                tail="low",
            ),
            0.0,
        )

        # Rank scan LLR: top 4 ranks out of 10
        r_stat = rank_scan_llr(n_in=4, rank_sum_in=7 + 8 + 9 + 10, n_total=10, tail="high")
        self.assertGreater(r_stat, 2.0)

    def test_gumbel_inference_sanity(self) -> None:
        rng = np.random.default_rng(12345)
        null_samples = rng.gumbel(loc=4.5, scale=1.2, size=200)

        for method in ("moments", "mle"):
            gumbel = GumbelInference(method=method).fit(null_samples)
            p_extreme = gumbel.p_value(20.0)
            p_typical = gumbel.p_value(4.5)
            p_low = gumbel.p_value(1.0)

            self.assertGreaterEqual(p_extreme, 0.0)
            self.assertLess(p_extreme, 1e-4)
            self.assertGreater(p_typical, 0.3)
            self.assertLess(p_typical, 0.9)
            self.assertGreater(p_low, p_typical)
            self.assertGreater(gumbel.critical_value(0.05), gumbel.loc)


class TestSpaceTimePoissonScan(unittest.TestCase):
    """Test retrospective & prospective Poisson cylindrical scans."""

    @staticmethod
    def _make_grid(side: int = 8) -> np.ndarray:
        gx, gy = np.meshgrid(np.arange(side, dtype=np.float64), np.arange(side, dtype=np.float64))
        return np.column_stack([gx.ravel(), gy.ravel()])

    def test_retrospective_poisson_recovery(self) -> None:
        coords = self._make_grid(8)  # 64 locations
        n_locs, n_times = coords.shape[0], 12
        rng = np.random.default_rng(42)
        baseline_rate = 1.5
        cases = rng.poisson(baseline_rate, size=(n_locs, n_times)).astype(np.float64)

        # Inject a tight outbreak around (2, 2) (radius <= 1.0 -> 5 grid cells) during t=4..6
        dists = np.linalg.norm(coords - np.array([2.0, 2.0]), axis=1)
        true_members = set(np.nonzero(dists <= 1.01)[0].tolist())
        self.assertEqual(len(true_members), 5)
        for m in true_members:
            cases[m, 4:7] += rng.poisson(12.0, size=3)

        model = SpaceTimePoissonScan(
            mode="retrospective",
            max_spatial_k=12,
            max_temporal_window=4,
            n_simulations=99,
            seed=42,
        )
        res = model.fit(coords=coords, cases=cases)
        primary = res.primary_cluster
        self.assertIsNotNone(primary)
        assert primary is not None
        self.assertLess(primary.p_value_mc, 0.05)
        self.assertIsNotNone(primary.p_value_gumbel)
        assert primary.p_value_gumbel is not None
        self.assertLess(primary.p_value_gumbel, 0.05)
        self.assertGreater(primary.relative_risk, 3.0)
        # Exact cluster member and temporal window recovery
        self.assertEqual(set(primary.member_indices), true_members)
        self.assertEqual((primary.t_start, primary.t_end), (4, 6))

        # Non-overlapping secondary clusters check
        if len(res.clusters) >= 2:
            sec = res.clusters[1]
            self.assertTrue(set(primary.member_indices).isdisjoint(sec.member_indices))

    def test_prospective_poisson_recovery(self) -> None:
        coords = self._make_grid(8)  # 64 locations
        n_locs, n_times = coords.shape[0], 14
        rng = np.random.default_rng(7)
        cases = rng.poisson(1.2, size=(n_locs, n_times)).astype(np.float64)

        # Inject an active outbreak anchored at the latest time steps t=11..13 around (5, 5)
        dists = np.linalg.norm(coords - np.array([5.0, 5.0]), axis=1)
        true_members = set(np.nonzero(dists <= 1.01)[0].tolist())
        for m in true_members:
            cases[m, 11:14] += rng.poisson(14.0, size=3)

        model = SpaceTimePoissonScan(
            mode="prospective",
            max_spatial_k=12,
            max_temporal_window=5,
            n_simulations=99,
            seed=7,
        )
        res = model.fit(coords=coords, cases=cases)
        primary = res.primary_cluster
        self.assertIsNotNone(primary)
        assert primary is not None
        self.assertEqual(primary.t_end, n_times - 1)
        self.assertEqual(primary.t_start, 11)
        self.assertEqual(set(primary.member_indices), true_members)
        self.assertLess(primary.p_value_mc, 0.05)


class TestSpaceTimePermutationScan(unittest.TestCase):
    """Test denominator-free Space-Time Permutation scan under non-uniform marginals."""

    def test_stp_recovery_non_uniform_marginals(self) -> None:
        gx, gy = np.meshgrid(np.arange(7, dtype=np.float64), np.arange(7, dtype=np.float64))
        coords = np.column_stack([gx.ravel(), gy.ravel()])  # 49 locations
        n_locs, n_times = coords.shape[0], 10
        rng = np.random.default_rng(101)

        # Strong non-uniform spatial weights (urban/rural gradient) & temporal seasonality
        spatial_w = np.exp(0.35 * coords[:, 0])
        spatial_w = spatial_w / spatial_w.sum()
        temporal_w = 1.0 + 0.8 * np.sin(np.linspace(0, 2 * math.pi, n_times))
        temporal_w = temporal_w / temporal_w.sum()

        expected_base = 1200.0 * np.outer(spatial_w, temporal_w)
        cases = rng.poisson(expected_base)

        # Inject a localized space-time interaction burst around (1, 1) during t=6..7
        dists = np.linalg.norm(coords - np.array([1.0, 1.0]), axis=1)
        true_members = set(np.nonzero(dists <= 1.01)[0].tolist())
        for m in true_members:
            cases[m, 6:8] += rng.poisson(18.0, size=2)

        model = SpaceTimePermutationScan(
            mode="retrospective",
            max_spatial_k=10,
            max_temporal_window=3,
            n_simulations=99,
            seed=101,
        )
        res = model.fit(coords=coords, cases=cases)
        primary = res.primary_cluster
        self.assertIsNotNone(primary)
        assert primary is not None
        self.assertLess(primary.p_value_mc, 0.05)
        self.assertEqual((primary.t_start, primary.t_end), (6, 7))
        # High precision & recall on the injected cluster under non-uniform marginals
        overlap = len(true_members.intersection(primary.member_indices))
        self.assertGreaterEqual(overlap / len(true_members), 0.8)


class TestContinuousMultimodalAndAlphaEarth(unittest.TestCase):
    """Test AlphaEarth dequantization, cosine drift, and ContinuousMultimodalScan."""

    def test_alphaearth_dequantization_and_nodata(self) -> None:
        raw = np.array([-128, -127, -64, 0, 64, 127], dtype=np.int8)
        deq = dequantize_alphaearth(raw)
        self.assertTrue(np.isnan(deq[0]))
        self.assertAlmostEqual(deq[1], -((127.0 / 127.5) ** 2), places=10)
        self.assertAlmostEqual(deq[2], -((64.0 / 127.5) ** 2), places=10)
        self.assertEqual(deq[3], 0.0)
        self.assertAlmostEqual(deq[4], (64.0 / 127.5) ** 2, places=10)
        self.assertAlmostEqual(deq[5], (127.0 / 127.5) ** 2, places=10)

    def test_continuous_gaussian_and_rank_64d_embedding_drift(self) -> None:
        gx, gy = np.meshgrid(np.arange(7, dtype=np.float64), np.arange(7, dtype=np.float64))
        coords = np.column_stack([gx.ravel(), gy.ravel()])  # 49 locations
        n_locs, n_times, dim = coords.shape[0], 6, 64
        rng = np.random.default_rng(2026)

        # Baseline 64D unit-sphere embeddings
        emb_t0 = rng.normal(size=(n_locs, n_times, dim))
        emb_t0 /= np.linalg.norm(emb_t0, axis=-1, keepdims=True)

        # Small background noise perturbation
        emb_t1 = emb_t0 + 0.08 * rng.normal(size=(n_locs, n_times, dim))

        # Inject strong semantic drift anomaly around (3, 3) during t=3..4
        dists = np.linalg.norm(coords - np.array([3.0, 3.0]), axis=1)
        true_members = set(np.nonzero(dists <= 1.01)[0].tolist())
        for m in true_members:
            emb_t1[m, 3:5, :] = -emb_t0[m, 3:5, :] + 0.1 * rng.normal(size=(2, dim))

        emb_t1 /= np.linalg.norm(emb_t1, axis=-1, keepdims=True)
        drift = cosine_drift(emb_t0, emb_t1)
        self.assertEqual(drift.shape, (n_locs, n_times))

        # Inject one NaN NoData cell outside the anomaly to verify NoData masking
        drift[0, 0] = np.nan

        for stat in ("normal", "rank"):
            scan = ContinuousMultimodalScan(
                statistic=stat,
                mode="retrospective",
                max_spatial_k=10,
                max_temporal_window=3,
                n_simulations=99,
                seed=2026,
            )
            res = scan.fit(coords=coords, values=drift)
            primary = res.primary_cluster
            self.assertIsNotNone(primary)
            assert primary is not None
            self.assertLess(primary.p_value_mc, 0.05)
            self.assertEqual(set(primary.member_indices), true_members)
            self.assertEqual((primary.t_start, primary.t_end), (3, 4))
            self.assertGreater(primary.mean_in, primary.mean_out)


class TestGeoParquetAndIOAdapters(unittest.TestCase):
    """Test GeoParquet roundtrip, GeoDataFrame export, Audit JSON, and DuckDB preamble."""

    def test_geoparquet_roundtrip_and_exports(self) -> None:
        rng = np.random.default_rng(99)
        rows = []
        for ix in range(5):
            for iy in range(5):
                loc_id = f"cell_{ix}_{iy}"
                pt = Point(float(ix * 1000), float(iy * 1000))
                for t in range(4):
                    c = int(rng.poisson(15 if (ix in (1, 2) and iy in (1, 2) and t >= 2) else 2))
                    rows.append(
                        {
                            "location_id": loc_id,
                            "time_step": t,
                            "cases": c,
                            "expected": 2.0,
                            "geometry": pt,
                        }
                    )

        gdf_in = gpd.GeoDataFrame(pd.DataFrame(rows), geometry="geometry", crs="EPSG:3857")
        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "panel.parquet"
            audit_path = Path(tmpdir) / "audit.json"
            gdf_in.to_parquet(pq_path)

            panel = from_geoparquet(
                pq_path,
                location_col="location_id",
                time_col="time_step",
                value_col="cases",
                expected_col="expected",
            )
            self.assertEqual(panel["coords"].shape, (25, 2))
            self.assertEqual(panel["values"].shape, (25, 4))
            self.assertEqual(panel["crs"], "EPSG:3857")

            res = SpaceTimePoissonScan(
                mode="prospective",
                max_spatial_k=8,
                max_temporal_window=3,
                n_simulations=49,
                seed=99,
            ).fit(
                coords=panel["coords"],
                cases=panel["values"],
                expected=panel["expected"],
                location_ids=panel["location_ids"],
                time_labels=panel["time_labels"],
                crs=panel["crs"],
            )

            out_gdf = res.to_geodataframe()
            self.assertIsInstance(out_gdf, gpd.GeoDataFrame)
            self.assertGreaterEqual(len(out_gdf), 1)
            self.assertEqual(out_gdf.crs.to_string(), "EPSG:3857")

            audit_str = res.to_audit_json(path=audit_path)
            self.assertTrue(audit_path.exists())
            parsed = json.loads(audit_str)
            self.assertEqual(parsed["pyscanstat_version"], pyscanstat.__version__)
            self.assertEqual(parsed["model"], "poisson")
            self.assertGreaterEqual(len(parsed["clusters"]), 1)

    def test_duckdb_preamble_and_optional_import(self) -> None:
        preamble = build_duckdb_spatial_preamble()
        self.assertIn("LOAD spatial;", preamble)
        self.assertIn("SET geometry_always_xy = true;", preamble)

        # Verify graceful ImportError when duckdb is absent
        try:
            import duckdb  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                from_duckdb("SELECT 1")


if __name__ == "__main__":
    unittest.main()
