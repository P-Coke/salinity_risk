from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

from salinity_risk.config import PipelineConfig
from salinity_risk.core.backend import resolve_backend
from salinity_risk.core.critic import compute_critic_weights, synthesize_group, synthesize_group_collection
from salinity_risk.core.directions import apply_directions_to_stack, direction_map
from salinity_risk.core.exporter import export_group_cache
from salinity_risk.core.formulas import FormulaEvaluator, load_formula_specs, safe_divide
from salinity_risk.core.l3 import (
    AhpEntropyPlan,
    L3Factor,
    ahp_weights_from_values,
    compute_ahp_from_matrix,
    synthesize_l3_ahp_entropy,
    validate_l3_plan,
)
from salinity_risk.core.index_calculator import (
    StreamingSampleQuantiles,
    compute_group_indices,
    compute_group_indices_collection,
    compute_groups_indices_collection_shared,
    compute_groups_indices_shared,
)
from salinity_risk.core.validators import assert_aligned_rasters
from salinity_risk.io.raster_io import build_output_profile
from salinity_risk.mapping import get_template_spec
from salinity_risk.mapping.jobs import (
    build_group_map_jobs,
    load_map_jobs,
    validate_map_jobs,
    validate_map_outputs,
    write_map_jobs,
)
from salinity_risk.production.annual import final_tif_name, load_annual_plan
from salinity_risk.validation import compare_rasters


def _build_test_raster(path: Path) -> None:
    height = 8
    width = 8
    rows, cols = np.indices((height, width), dtype=np.float32)
    bands = np.stack(
        [
            0.1 + 0.01 * cols,
            0.2 + 0.02 * rows,
            0.3 + 0.01 * (rows + cols),
            0.4 + 0.01 * rows,
            0.5 + 0.02 * cols,
            0.6 + 0.02 * (rows + cols)
        ],
        axis=0,
    ).astype(np.float32)
    bands[:, 0, 0] = np.float32(-3.4028235e38)
    bands[2, 1, 1] = 0.0
    bands[0, 2, 2] = 0.0

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 6,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(100.0, 40.0, 30.0, 30.0),
        "nodata": np.float32(-3.4028235e38),
        "compress": "lzw",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)


def _split_test_raster(source: Path, left_path: Path, right_path: Path) -> tuple[Path, Path]:
    with rasterio.open(source) as src:
        half_width = src.width // 2
        windows = {
            left_path: rasterio.windows.Window(col_off=0, row_off=0, width=half_width, height=src.height),
            right_path: rasterio.windows.Window(col_off=half_width, row_off=0, width=src.width - half_width, height=src.height),
        }
        for target, window in windows.items():
            profile = src.profile.copy()
            profile.update(width=int(window.width), height=int(window.height), transform=src.window_transform(window))
            with rasterio.open(target, "w", **profile) as dst:
                dst.write(src.read(window=window))
    return left_path, right_path


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.input_path = self.root / "input.tif"
        self.formula_config_path = Path(__file__).resolve().parents[1] / "config" / "formulas.json"
        _build_test_raster(self.input_path)
        self.config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.formula_config_path,
            output_root=self.root / "output",
            log_path=self.root / "ecomonitor.log",
            run_name="test_run",
            percentile_method="sample",
            percentile_bins=256,
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
        )
        self.logger = logging.getLogger(f"test-{id(self)}")
        self.logger.handlers.clear()
        self.logger.addHandler(logging.NullHandler())

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_formula_config_loads(self) -> None:
        groups = load_formula_specs(self.config.formula_config_path)
        self.assertIn("B1", groups)
        self.assertIn("B3", groups)
        self.assertEqual(groups["B2"][0].abbr, "CLEX")
        self.assertEqual(groups["B3"][0].abbr, "RVI")

    def test_b3_formula_config_matches_latest_vegetation_indices(self) -> None:
        specs = {spec.abbr: spec for spec in load_formula_specs(self.config.formula_config_path)["B3"]}
        self.assertEqual(
            tuple(specs),
            ("RVI", "DVI", "NLI", "GDVI", "ENDVI", "OSAVI", "NDVI", "MSAVI", "IPVI", "GVMI"),
        )
        self.assertEqual(specs["NLI"].expression, "(NIR^2 - R) / (NIR^2 + R)")
        self.assertEqual(specs["ENDVI"].expression, "(NIR + SWIR1 - R) / (NIR + SWIR2 + R)")
        self.assertEqual(specs["OSAVI"].expression, "(NIR - R) / (NIR + R + 0.16)")
        self.assertEqual(specs["OSAVI"].required_bands, ("NIR", "R"))

    def test_direction_metadata_is_applied_to_normalized_stack(self) -> None:
        specs = load_formula_specs(self.config.formula_config_path)["B2"]
        stack = np.array(
            [
                [[0.2]],
                [[0.3]],
                [[0.4]],
                [[0.5]],
            ],
            dtype=np.float32,
        )
        directed = apply_directions_to_stack(stack.copy(), specs)
        self.assertEqual(direction_map(specs)["CLEX"], "negative")
        self.assertAlmostEqual(float(directed[0, 0, 0]), 0.8)
        self.assertAlmostEqual(float(directed[1, 0, 0]), 0.3)
        self.assertAlmostEqual(float(directed[2, 0, 0]), 0.6)
        self.assertAlmostEqual(float(directed[3, 0, 0]), 0.5)

    def test_l3_plan_validation_contract(self) -> None:
        plan = AhpEntropyPlan(
            factors=(
                L3Factor("B1", "盐渍化", Path("B1.tif")),
                L3Factor("B2", "土壤", Path("B2.tif")),
            ),
            ahp_matrix=((1.0, 2.0), (0.5, 1.0)),
        )
        validate_l3_plan(plan)
        invalid = AhpEntropyPlan(factors=plan.factors, ahp_matrix=((1.0,),))
        with self.assertRaises(ValueError):
            validate_l3_plan(invalid)

    def test_l3_ahp_matrix_weights_and_consistency(self) -> None:
        result = compute_ahp_from_matrix(((1.0, 2.0), (0.5, 1.0)))
        np.testing.assert_allclose(result.weights, np.array([2 / 3, 1 / 3]), rtol=1e-6)
        self.assertLessEqual(result.consistency_ratio, 0.1)

    def test_l3_ahp_entropy_synthesis_writes_normalized_result(self) -> None:
        factor_paths = []
        for idx, group in enumerate(("B1", "B2", "B3", "B4"), start=1):
            path = self.root / f"{group}.tif"
            factor_paths.append(path)
            values = np.linspace(0.1 * idx, 0.1 * idx + 0.6, 64, dtype=np.float32).reshape(8, 8)
            values[0, 0] = -9999.0
            profile = {
                "driver": "GTiff",
                "height": 8,
                "width": 8,
                "count": 1,
                "dtype": "float32",
                "crs": "EPSG:4326",
                "transform": from_origin(100.0, 40.0, 30.0, 30.0),
                "nodata": -9999.0,
                "compress": "lzw",
            }
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(values, 1)

        factors = tuple(
            L3Factor(group=group, name=name, raster_path=path)
            for group, name, path in zip(("B1", "B2", "B3", "B4"), ("CSI", "CSOIL", "CVEG", "CGEO"), factor_paths)
        )
        plan = AhpEntropyPlan(factors=factors, ahp_matrix=())
        config = PipelineConfig(
            input_path=factor_paths[0],
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output",
            log_path=self.root / "l3.log",
            processing_tile_size=4,
            output_blockxsize=16,
            output_blockysize=16,
            window_log_interval=0,
        )
        result = synthesize_l3_ahp_entropy(
            plan,
            output_path=self.root / "SSR_norm_2020.tif",
            report_dir=self.root / "reports",
            ahp_weights=ahp_weights_from_values((0.4, 0.3, 0.2, 0.1)),
            config=config,
            logger=self.logger,
        )
        self.assertTrue(result.output_path.exists())
        self.assertTrue(result.report_json_path.exists())
        self.assertEqual(result.valid_pixel_count, 63)
        self.assertAlmostEqual(float(result.combined_weights.sum()), 1.0)
        with rasterio.open(result.output_path) as dataset:
            array = dataset.read(1)
            valid = array[array != dataset.nodata]
            self.assertGreaterEqual(float(valid.min()), 0.0)
            self.assertLessEqual(float(valid.max()), 1.0)

    def test_map_templates_are_registered_assets(self) -> None:
        index_template = get_template_spec("index_continuous")
        composite_template = get_template_spec("b2_composite")
        self.assertTrue(index_template.path.exists())
        self.assertIn("YEAR", index_template.placeholders)
        self.assertEqual(composite_template.legend_title, "综合土壤指数")

    def test_map_export_jobs_are_config_driven_and_validated(self) -> None:
        raster_root = self.root / "maps"
        year_root = raster_root / "2020" / "B2"
        year_root.mkdir(parents=True)
        for name in ["CLEX_norm_2020.tif", "GYEX_norm_2020.tif", "CAEX_norm_2020.tif", "BI_norm_2020.tif", "CSOIL_norm_2020.tif"]:
            (year_root / name).write_bytes(b"placeholder")

        jobs = build_group_map_jobs(
            raster_root=raster_root,
            output_root=None,
            formula_config_path=self.config.formula_config_path,
            group="B2",
            years=("2020",),
            year_suffix=True,
        )
        self.assertEqual(len(jobs), 5)
        self.assertEqual(jobs[-1].legend_title, "综合土壤指数")
        validate_map_jobs(jobs)

        plan_path = self.root / "map_jobs.json"
        write_map_jobs(jobs, plan_path)
        payload = json.loads(plan_path.read_text(encoding="utf-8"))
        self.assertEqual(payload[0]["template_key"], "index_continuous")
        self.assertTrue(payload[-1]["output_png_path"].endswith("CSOIL_norm_2020.png"))

        for job in jobs:
            job.output_mxd_path.parent.mkdir(parents=True, exist_ok=True)
            job.output_mxd_path.write_bytes(b"mxd")
            job.output_png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + (b"0" * 128))
        loaded_jobs = load_map_jobs(plan_path)
        validate_map_outputs(loaded_jobs, min_png_bytes=32)

    def test_annual_plan_loader_and_output_naming(self) -> None:
        plan_path = self.root / "annual_plan.json"
        payload = {
            "project_root": str(self.root),
            "python_executable": "python",
            "base_config_path": str(self.root / "base.json"),
            "local_root": str(self.root / "local"),
            "final_root": str(self.root / "final"),
            "group": "B2",
            "years": [{"year": "2020", "source_path": str(self.root / "2020.tif")}],
            "output_year_suffix": True,
            "config_overrides": {"percentile_sample_mode": "legacy_duplicate"},
        }
        plan_path.write_text(json.dumps(payload), encoding="utf-8")
        plan = load_annual_plan(plan_path)
        self.assertEqual(plan.group, "B2")
        self.assertEqual(plan.years[0].year, "2020")
        self.assertEqual(plan.config_overrides["percentile_sample_mode"], "legacy_duplicate")
        self.assertEqual(final_tif_name("CLEX_norm", "2020", True), "CLEX_norm_2020.tif")

    def test_output_profile_respects_compression_config(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_compress="DEFLATE",
            output_predictor=3,
            output_tiled=True,
            output_blockxsize=256,
            output_blockysize=256,
        )
        with rasterio.open(self.input_path) as dataset:
            profile = build_output_profile(dataset, config)
        self.assertEqual(profile["compress"], "deflate")
        self.assertEqual(profile["predictor"], 3)
        self.assertTrue(profile["tiled"])
        self.assertEqual(profile["blockxsize"], 256)
        self.assertEqual(profile["blockysize"], 256)

    def test_formula_evaluator_and_safe_divide(self) -> None:
        backend = resolve_backend("numpy")
        evaluator = FormulaEvaluator("(R / NIR) * 100")
        bands = {
            "R": np.array([[1.0, 2.0]], dtype=np.float32),
            "NIR": np.array([[0.0, 2.0]], dtype=np.float32),
        }
        result, valid = evaluator.evaluate(bands, 1e-6, backend)
        self.assertFalse(bool(valid[0, 0]))
        self.assertAlmostEqual(float(result[0, 1]), 100.0)

        divided, divided_valid = safe_divide(bands["R"], bands["NIR"], 1e-6, backend)
        self.assertTrue(np.isnan(divided[0, 0]))
        self.assertTrue(bool(divided_valid[0, 1]))

    def test_formula_evaluator_numexpr_matches_numpy(self) -> None:
        backend = resolve_backend("numpy")
        evaluator = FormulaEvaluator("(NIR - R) / (NIR + R)")
        bands = {
            "R": np.array([[0.2, 0.3], [0.1, 0.4]], dtype=np.float32),
            "NIR": np.array([[0.6, 0.7], [0.1, 0.0]], dtype=np.float32),
        }
        numpy_result, numpy_valid = evaluator.evaluate(bands, 1e-6, backend, "numpy")
        numexpr_result, numexpr_valid = evaluator.evaluate(bands, 1e-6, backend, "numexpr")
        self.assertTrue(np.array_equal(numpy_valid, numexpr_valid))
        np.testing.assert_allclose(numpy_result[numpy_valid], numexpr_result[numpy_valid], rtol=1e-6, atol=1e-6)

    def test_formula_evaluator_supports_sqrt(self) -> None:
        backend = resolve_backend("numpy")
        evaluator = FormulaEvaluator("sqrt(G * R)")
        bands = {
            "G": np.array([[4.0, 9.0]], dtype=np.float32),
            "R": np.array([[9.0, 16.0]], dtype=np.float32),
        }
        result, valid = evaluator.evaluate(bands, 1e-6, backend, "numpy")
        self.assertTrue(np.all(valid))
        np.testing.assert_allclose(result, np.array([[6.0, 12.0]], dtype=np.float32))

    def test_streaming_sample_quantiles_tracks_quantile(self) -> None:
        estimator = StreamingSampleQuantiles(sample_size=2048, seed=42)
        values = np.linspace(0.0, 1.0, 20000, dtype=np.float32)
        estimator.update(values[:10000])
        estimator.update(values[10000:])
        self.assertLess(abs(estimator.percentile(2.0) - 0.02), 0.02)
        self.assertLess(abs(estimator.percentile(98.0) - 0.98), 0.02)

    def test_streaming_sample_quantiles_supports_legacy_float32_mode(self) -> None:
        estimator = StreamingSampleQuantiles(
            sample_size=16,
            seed=42,
            key_dtype="float32",
            mode="legacy_duplicate",
        )
        values = np.linspace(0.0, 1.0, 128, dtype=np.float32)
        estimator.update(values)
        self.assertEqual(estimator.keys.dtype, np.float32)
        self.assertEqual(estimator.filled, 16)
        self.assertEqual(estimator.count, 128)

    def test_configured_sample_quantile_mode_is_used_by_layer1(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            percentile_method="sample",
            percentile_sample_size=16,
            percentile_sample_key_dtype="float32",
            percentile_sample_mode="legacy_duplicate",
        )
        estimator = StreamingSampleQuantiles(
            config.percentile_sample_size,
            config.random_seed,
            config.percentile_sample_key_dtype,
            config.percentile_sample_mode,
        )
        self.assertEqual(estimator.keys.dtype, np.float32)
        self.assertEqual(estimator.mode, "legacy_duplicate")

    def test_backend_resolution_falls_back_when_cupy_missing(self) -> None:
        backend = resolve_backend("cupy")
        self.assertIn(backend.name, {"numpy", "cupy"})
        self.assertIsNotNone(backend.xp)

    def test_alignment_validator_rejects_transform_mismatch(self) -> None:
        shifted_path = self.root / "shifted.tif"
        _build_test_raster(shifted_path)
        with rasterio.open(shifted_path, "r+") as dataset:
            dataset.transform = from_origin(101.0, 40.0, 30.0, 30.0)
        with rasterio.open(self.input_path) as first, rasterio.open(shifted_path) as second:
            with self.assertRaises(ValueError):
                assert_aligned_rasters([first, second], "alignment test")

    def test_raster_compare_reports_numeric_and_mask_differences(self) -> None:
        ref_path = self.root / "ref.tif"
        cur_path = self.root / "cur.tif"
        profile = {
            "driver": "GTiff",
            "height": 2,
            "width": 2,
            "count": 1,
            "dtype": "float32",
            "crs": "EPSG:4326",
            "transform": from_origin(0.0, 2.0, 1.0, 1.0),
            "nodata": -9999.0,
        }
        with rasterio.open(ref_path, "w", **profile) as dst:
            dst.write(np.array([[0.0, 1.0], [2.0, -9999.0]], dtype=np.float32), 1)
        with rasterio.open(cur_path, "w", **profile) as dst:
            dst.write(np.array([[0.0, 1.1], [2.0, 0.0]], dtype=np.float32), 1)
        result = compare_rasters(ref_path, cur_path, tile_size=2)
        self.assertEqual(result.valid_pixel_count, 3)
        self.assertEqual(result.nodata_mismatch_count, 1)
        self.assertAlmostEqual(result.max_abs_diff, 0.1, places=6)

    def test_critic_weights_sum_to_one(self) -> None:
        samples = np.array(
            [
                [0.1, 0.1, 0.5],
                [0.2, 0.2, 0.1],
                [0.3, 0.3, 0.9],
                [0.4, 0.4, 0.2]
            ],
            dtype=np.float32,
        )
        _, _, _, weights = compute_critic_weights(samples, 1e-6)
        self.assertAlmostEqual(float(np.sum(weights)), 1.0, places=6)
        self.assertLessEqual(float(weights[0]), float(weights[2]))

    def test_end_to_end_layer1_and_layer2(self) -> None:
        compute_group_indices(self.config, "B1", self.logger)
        compute_group_indices(self.config, "B2", self.logger)
        synthesize_group(self.config, "B1", self.logger)
        synthesize_group(self.config, "B2", self.logger)

        expected_paths = [
            self.config.layer1_group_dir("B1") / "SI1_norm.tif",
            self.config.layer1_group_dir("B2") / "BI_norm.tif",
            self.config.layer2_group_dir("B1") / "CSI_norm.tif",
            self.config.layer2_group_dir("B2") / "CSOIL_norm.tif",
            self.config.layer1_report_dir() / "B1_index_stats.csv",
            self.config.layer2_report_dir() / "B2_critic_weights.csv",
            self.config.manifest_dir() / "B1_layer1_manifest.json"
        ]
        for path in expected_paths:
            self.assertTrue(path.exists(), path)

        with rasterio.open(self.config.layer2_group_dir("B2") / "CSOIL_norm.tif") as dataset:
            data = dataset.read(1)
            valid = data != self.config.nodata_output
            self.assertTrue(np.any(valid))
            self.assertGreaterEqual(float(np.min(data[valid])), 0.0)
            self.assertLessEqual(float(np.max(data[valid])), 1.0)

    def test_layer1_per_index_mode_outputs_incrementally(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_per_index",
            log_path=self.root / "per_index.log",
            run_name="per_index_run",
            percentile_method="sample",
            percentile_bins=256,
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="per_index",
        )
        summaries = compute_group_indices(config, "B1", self.logger)
        self.assertGreater(len(summaries), 0)
        self.assertTrue((config.layer1_group_dir("B1") / "SI1_norm.tif").exists())
        self.assertTrue((config.manifest_dir() / "B1_SI1_layer1_checkpoint.json").exists())
        self.assertTrue((config.manifest_dir() / "B1_layer1_checkpoint.json").exists())

    def test_group_batch_mode_outputs_group_results(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_group_batch",
            log_path=self.root / "group_batch.log",
            run_name="group_batch_run",
            percentile_method="histogram",
            percentile_bins=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="group_batch",
            processing_tile_size=4,
        )
        summaries = compute_group_indices(config, "B2", self.logger)
        self.assertEqual(len(summaries), 4)
        self.assertTrue((config.layer1_group_dir("B2") / "BI_norm.tif").exists())
        self.assertTrue((config.layer1_report_dir() / "B2_index_stats.csv").exists())

    def test_zarr_cache_pipeline_and_exports(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_zarr",
            log_path=self.root / "zarr.log",
            run_name="zarr_run",
            percentile_method="sample",
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="per_index",
            normalized_cache_backend="zarr_uint16",
            export_float32_outputs=False,
            quantized_valid_max=62500,
            quantized_nodata=65525,
            zarr_chunk_size=4,
        )
        compute_group_indices(config, "B2", self.logger)
        synthesize_group(config, "B2", self.logger)
        exported = export_group_cache(config, "B2", self.logger, "normalized", ["BI"])
        exported_raw = export_group_cache(config, "B2", self.logger, "clipped_raw", ["BI"])
        self.assertTrue(config.layer1_cache_path("B2").exists())
        self.assertTrue((config.layer2_group_dir("B2") / "CSOIL_norm.tif").exists())
        self.assertEqual(len(exported), 1)
        self.assertEqual(len(exported_raw), 1)
        self.assertTrue(exported[0].exists())
        self.assertTrue(exported_raw[0].exists())

    def test_uint16_tif_cache_pipeline_and_exports(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_qtif",
            log_path=self.root / "qtif.log",
            run_name="qtif_run",
            percentile_method="sample",
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="per_index",
            normalized_cache_backend="uint16_tif",
            export_float32_outputs=False,
            processing_tile_size=16,
            cache_blockxsize=16,
            cache_blockysize=16,
            quantized_valid_max=62500,
            quantized_nodata=65525,
        )
        compute_group_indices(config, "B2", self.logger)
        synthesize_group(config, "B2", self.logger)
        exported = export_group_cache(config, "B2", self.logger, "normalized", ["BI"])
        self.assertTrue(config.quantized_cache_path("B2", "BI").exists())
        self.assertTrue((config.layer2_group_dir("B2") / "CSOIL_norm.tif").exists())
        self.assertEqual(len(exported), 1)
        self.assertTrue(exported[0].exists())

    def test_multiband_uint16_tif_cache_pipeline_and_exports(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_multiband",
            log_path=self.root / "multiband.log",
            run_name="multiband_run",
            percentile_method="sample",
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="group_batch",
            normalized_cache_backend="multiband_uint16_tif",
            export_float32_outputs=False,
            processing_tile_size=16,
            cache_blockxsize=16,
            cache_blockysize=16,
            quantized_valid_max=62500,
            quantized_nodata=65525,
        )
        compute_group_indices(config, "B2", self.logger)
        synthesize_group(config, "B2", self.logger)
        exported = export_group_cache(config, "B2", self.logger, "normalized", ["BI"])
        self.assertTrue(config.multiband_cache_path("B2").exists())
        self.assertTrue((config.layer2_group_dir("B2") / "CSOIL_norm.tif").exists())
        self.assertEqual(len(exported), 1)
        self.assertTrue(exported[0].exists())

    def test_shared_multi_group_batch_single_input_outputs_groups(self) -> None:
        config = PipelineConfig(
            input_path=self.input_path,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_shared",
            log_path=self.root / "shared.log",
            run_name="shared_run",
            percentile_method="sample",
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="shared_multi_group_batch",
            normalized_cache_backend="multiband_uint16_tif",
            enabled_groups=("B1", "B2"),
            processing_tile_size=4,
            cache_blockxsize=16,
            cache_blockysize=16,
        )
        compute_groups_indices_shared(config, ("B1", "B2"), self.logger)
        synthesize_group(config, "B1", self.logger)
        synthesize_group(config, "B2", self.logger)
        self.assertTrue(config.multiband_cache_path("B1").exists())
        self.assertTrue(config.multiband_cache_path("B2").exists())
        self.assertTrue((config.layer2_group_dir("B1") / "CSI_norm.tif").exists())
        self.assertTrue((config.layer2_group_dir("B2") / "CSOIL_norm.tif").exists())

    def test_global_collection_consistency_outputs_collection_reports(self) -> None:
        tile_dir = self.root / "tiles"
        tile_dir.mkdir()
        tile_left, tile_right = _split_test_raster(self.input_path, tile_dir / "tile_left.tif", tile_dir / "tile_right.tif")
        config = PipelineConfig(
            input_path=tile_dir,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_collection",
            log_path=self.root / "collection.log",
            run_name="collection_run",
            input_collection_mode="directory",
            collection_consistency="global",
            percentile_method="histogram",
            percentile_bins=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="per_group",
            normalized_cache_backend="float32_tif",
            processing_tile_size=4,
        )
        input_paths = (tile_left, tile_right)
        compute_group_indices_collection(config, "B2", input_paths, self.logger)
        synthesize_group_collection(config, "B2", input_paths, self.logger)

        global_report = config.layer1_report_dir() / "B2_global_thresholds.csv"
        layer2_weights = config.layer2_report_dir() / "B2_critic_weights.csv"
        self.assertTrue(global_report.exists())
        self.assertTrue(layer2_weights.exists())
        self.assertTrue((config.with_input_path(tile_left).layer2_group_dir("B2") / "CSOIL_norm.tif").exists())
        self.assertTrue((config.with_input_path(tile_right).layer2_group_dir("B2") / "CSOIL_norm.tif").exists())

        left_report = self.root / "output_collection" / "reports" / "layer1" / "tile_left" / "collection_run" / "B2_index_stats.csv"
        right_report = self.root / "output_collection" / "reports" / "layer1" / "tile_right" / "collection_run" / "B2_index_stats.csv"
        left_df = pd.read_csv(left_report)
        right_df = pd.read_csv(right_report)
        left_row = left_df[left_df["abbreviation"] == "BI"].iloc[0]
        right_row = right_df[right_df["abbreviation"] == "BI"].iloc[0]
        self.assertAlmostEqual(float(left_row["p2"]), float(right_row["p2"]), places=6)
        self.assertAlmostEqual(float(left_row["p98"]), float(right_row["p98"]), places=6)

    def test_group_batch_collection_mode_writes_group_batch_manifest(self) -> None:
        tile_dir = self.root / "tiles_group_batch"
        tile_dir.mkdir()
        tile_left, tile_right = _split_test_raster(self.input_path, tile_dir / "tile_left.tif", tile_dir / "tile_right.tif")
        config = PipelineConfig(
            input_path=tile_dir,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_group_batch_collection",
            log_path=self.root / "group_batch_collection.log",
            run_name="group_batch_collection_run",
            input_collection_mode="directory",
            collection_consistency="global",
            percentile_method="histogram",
            percentile_bins=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="group_batch",
            normalized_cache_backend="float32_tif",
            processing_tile_size=4,
        )
        input_paths = (tile_left, tile_right)
        compute_group_indices_collection(config, "B2", input_paths, self.logger)
        manifest_path = config.manifest_dir() / "B2_layer1_collection_manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["layer1_execution_mode"], "group_batch")
        self.assertEqual(manifest["mode"], "global_collection")

    def test_shared_multi_group_batch_collection_global_outputs(self) -> None:
        tile_dir = self.root / "tiles_shared_collection"
        tile_dir.mkdir()
        tile_left, tile_right = _split_test_raster(self.input_path, tile_dir / "tile_left.tif", tile_dir / "tile_right.tif")
        config = PipelineConfig(
            input_path=tile_dir,
            formula_config_path=self.config.formula_config_path,
            output_root=self.root / "output_shared_collection",
            log_path=self.root / "shared_collection.log",
            run_name="shared_collection_run",
            input_collection_mode="directory",
            collection_consistency="global",
            percentile_method="sample",
            percentile_sample_size=256,
            sample_size=32,
            window_log_interval=1,
            layer1_execution_mode="shared_multi_group_batch",
            normalized_cache_backend="multiband_uint16_tif",
            enabled_groups=("B2", "B3"),
            processing_tile_size=4,
            cache_blockxsize=16,
            cache_blockysize=16,
        )
        input_paths = (tile_left, tile_right)
        compute_groups_indices_collection_shared(config, ("B2", "B3"), input_paths, self.logger)
        synthesize_group_collection(config, "B2", input_paths, self.logger)
        self.assertTrue((config.with_input_path(tile_left).multiband_cache_path("B2")).exists())
        self.assertTrue((config.with_input_path(tile_right).multiband_cache_path("B3")).exists())
        self.assertTrue((config.with_input_path(tile_left).layer2_group_dir("B2") / "CSOIL_norm.tif").exists())


if __name__ == "__main__":
    unittest.main()
