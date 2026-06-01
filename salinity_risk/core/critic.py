from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from salinity_risk.config import PipelineConfig
from salinity_risk.core.backend import ArrayBackend, resolve_backend
from salinity_risk.core.directions import apply_directions_to_stack, direction_map
from salinity_risk.core.formulas import FormulaSpec, load_formula_specs
from salinity_risk.core.progress import ProgressTracker
from salinity_risk.core.validators import assert_aligned_rasters
from salinity_risk.io.raster_io import build_output_profile, ensure_parent, iter_windows, open_output_dataset, read_single_band
from salinity_risk.io.cache_io import open_cache_reader_with_stack


def compute_critic_weights(samples: np.ndarray, eps: float, backend: ArrayBackend | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    backend = backend or resolve_backend("numpy")
    if samples.ndim != 2:
        raise ValueError(f"Samples must be 2D, got shape {samples.shape}.")
    if samples.shape[0] < 2:
        raise ValueError("CRITIC requires at least two sampled pixels.")

    samples = backend.astype_float32(backend.to_device(samples))
    variability = backend.std(samples, axis=0, ddof=1)
    correlation = backend.corrcoef(samples)
    correlation = backend.nan_to_num(correlation, nan=0.0)
    backend.fill_diagonal(correlation, 1.0)
    conflict = backend.sum(1.0 - correlation, axis=0)
    information = variability * conflict
    total_information = backend.scalar_to_cpu(backend.sum(information))
    if total_information <= eps:
        weights = backend.full(samples.shape[1], 1.0 / samples.shape[1])
    else:
        weights = backend.astype_float32(information / backend.xp.float32(total_information))
    return (
        backend.to_cpu(variability),
        backend.to_cpu(conflict),
        backend.to_cpu(information),
        backend.to_cpu(weights),
    )


def _group_specs(config: PipelineConfig, group: str) -> tuple[FormulaSpec, ...]:
    return load_formula_specs(config.formula_config_path)[group]


def _input_paths(config: PipelineConfig, group: str) -> list[Path]:
    return [config.layer1_group_dir(group) / f"{spec.abbr}_norm.tif" for spec in _group_specs(config, group)]


def _cache_input_paths(config: PipelineConfig, group: str) -> list[str]:
    if config.normalized_cache_backend == "zarr_uint16":
        return [str(config.layer1_cache_path(group))]
    if config.normalized_cache_backend == "multiband_uint16_tif":
        return [str(config.multiband_cache_path(group))]
    return [str(config.quantized_cache_path(group, spec.abbr)) for spec in _group_specs(config, group)]


def _collection_cache_input_paths(config: PipelineConfig, group: str, input_paths: tuple[Path, ...]) -> list[str]:
    paths: list[str] = []
    for input_path in input_paths:
        tile_config = config.with_input_path(input_path)
        paths.extend(_cache_input_paths(tile_config, group))
    return paths


def _stack_arrays(datasets: list[rasterio.io.DatasetReader], specs: tuple[FormulaSpec, ...], window) -> np.ndarray:
    arrays = [read_single_band(dataset, window, nodata_to_nan=True) for dataset in datasets]
    return apply_directions_to_stack(np.stack(arrays, axis=0).astype(np.float32, copy=False), specs)


def _stack_cache_arrays(cache_reader, specs: tuple[FormulaSpec, ...], window) -> np.ndarray:
    return apply_directions_to_stack(cache_reader.read_stack_window([spec.abbr for spec in specs], window), specs)


def _reservoir_update(
    current_keys: np.ndarray | None,
    current_samples: np.ndarray | None,
    new_samples: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if new_samples.size == 0:
        return (
            np.empty(0, dtype=np.float32) if current_keys is None else current_keys,
            np.empty((0, 0), dtype=np.float32) if current_samples is None else current_samples,
        )
    new_keys = rng.random(new_samples.shape[0], dtype=np.float32)
    if current_keys is None or current_samples is None:
        keys = new_keys
        samples = new_samples
    else:
        keys = np.concatenate([current_keys, new_keys], axis=0)
        samples = np.concatenate([current_samples, new_samples], axis=0)
    if keys.size <= sample_size:
        return keys, samples
    keep = np.argpartition(keys, sample_size - 1)[:sample_size]
    return keys[keep], samples[keep]


def _write_manifest(config: PipelineConfig, group: str, payload: dict) -> None:
    manifest_path = config.manifest_dir() / f"{group}_layer2_manifest.json"
    ensure_parent(manifest_path)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def synthesize_group(config: PipelineConfig, group: str, logger: logging.Logger) -> dict[str, float]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    specs = _group_specs(config, group)
    output_dir = config.layer2_group_dir(group)
    report_dir = config.layer2_report_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Layer2 start for %s from %s with backend=%s normalized_cache_backend=%s",
        group,
        config.layer1_group_dir(group),
        backend.name,
        config.normalized_cache_backend,
    )
    rng = np.random.default_rng(config.random_seed)
    sampled_keys: np.ndarray | None = None
    sampled_values: np.ndarray | None = None
    total_valid = 0

    input_paths = _input_paths(config, group) if config.normalized_cache_backend == "float32_tif" else []

    if config.normalized_cache_backend == "float32_tif":
        with ExitStack() as stack:
            datasets = [stack.enter_context(rasterio.open(path)) for path in input_paths]
            assert_aligned_rasters(datasets, f"{group} CRITIC alignment")
            reference = datasets[0]
            total_windows = sum(1 for _ in iter_windows(reference, config.processing_tile_size))
            sample_progress = ProgressTracker(logger, f"Layer2 {group} sample pass", total_windows, config.window_log_interval)
            raw_progress = ProgressTracker(logger, f"Layer2 {group} raw pass", total_windows, config.window_log_interval)
            write_progress = ProgressTracker(logger, f"Layer2 {group} write pass", total_windows, config.window_log_interval)

            for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                stack_values = _stack_arrays(datasets, specs, window)
                valid = np.all(np.isfinite(stack_values), axis=0)
                flat_values = stack_values[:, valid].T.astype(np.float32, copy=False)
                total_valid += int(flat_values.shape[0])
                if flat_values.size:
                    sampled_keys, sampled_values = _reservoir_update(
                        sampled_keys,
                        sampled_values,
                        flat_values,
                        config.sample_size,
                        rng,
                    )
                sample_progress.update(window_idx)

            if sampled_values is None or sampled_values.shape[0] == 0:
                raise ValueError(f"{group} has no valid shared pixels for CRITIC.")
            if sampled_values.shape[0] < config.sample_size:
                logger.warning(
                    "%s sample pool smaller than requested: requested=%s actual=%s",
                    group,
                    config.sample_size,
                    sampled_values.shape[0],
                )

            variability, conflict, information, weights = compute_critic_weights(sampled_values, config.eps, backend)
            weights_device = backend.to_device(weights)

            raw_min = np.inf
            raw_max = -np.inf
            for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                stack_values = _stack_arrays(datasets, specs, window)
                valid = np.all(np.isfinite(stack_values), axis=0)
                if np.any(valid):
                    stack_device = backend.to_device(stack_values)
                    valid_device = backend.from_bool_mask(valid)
                    weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                    weighted_cpu = backend.to_cpu(weighted)
                    raw_min = min(raw_min, float(np.min(weighted_cpu)))
                    raw_max = max(raw_max, float(np.max(weighted_cpu)))
                raw_progress.update(window_idx)

            profile = build_output_profile(reference, config)
            output_path = output_dir / f"{config.summary_name(group)}_norm.tif"
            norm_min = np.inf
            norm_max = -np.inf
            with open_output_dataset(output_path, profile) as writer:
                for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                    stack_values = _stack_arrays(datasets, specs, window)
                    valid = np.all(np.isfinite(stack_values), axis=0)
                    output = np.full(valid.shape, config.nodata_output, dtype=np.float32)
                    if np.any(valid):
                        stack_device = backend.to_device(stack_values)
                        valid_device = backend.from_bool_mask(valid)
                        weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                        if raw_max - raw_min <= config.eps:
                            normalized = backend.zeros_like(weighted)
                        else:
                            normalized = backend.astype_float32(
                                (weighted - raw_min) / backend.xp.float32(raw_max - raw_min)
                            )
                        normalized_cpu = backend.to_cpu(normalized)
                        output[valid] = normalized_cpu
                        norm_min = min(norm_min, float(np.min(normalized_cpu)))
                        norm_max = max(norm_max, float(np.max(normalized_cpu)))
                    writer.write(output, 1, window=window)
                    write_progress.update(window_idx)
    else:
        with ExitStack() as stack:
            cache_reader = open_cache_reader_with_stack(config, group, stack)
            with rasterio.open(config.input_path) as reference:
                total_windows = sum(1 for _ in iter_windows(reference, config.processing_tile_size))
                sample_progress = ProgressTracker(logger, f"Layer2 {group} sample pass", total_windows, config.window_log_interval)
                raw_progress = ProgressTracker(logger, f"Layer2 {group} raw pass", total_windows, config.window_log_interval)
                write_progress = ProgressTracker(logger, f"Layer2 {group} write pass", total_windows, config.window_log_interval)

                for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                    stack_values = _stack_cache_arrays(cache_reader, specs, window)
                    valid = np.all(np.isfinite(stack_values), axis=0)
                    flat_values = stack_values[:, valid].T.astype(np.float32, copy=False)
                    total_valid += int(flat_values.shape[0])
                    if flat_values.size:
                        sampled_keys, sampled_values = _reservoir_update(
                            sampled_keys,
                            sampled_values,
                            flat_values,
                            config.sample_size,
                            rng,
                        )
                    sample_progress.update(window_idx)

                if sampled_values is None or sampled_values.shape[0] == 0:
                    raise ValueError(f"{group} has no valid shared pixels for CRITIC.")
                if sampled_values.shape[0] < config.sample_size:
                    logger.warning(
                        "%s sample pool smaller than requested: requested=%s actual=%s",
                        group,
                        config.sample_size,
                        sampled_values.shape[0],
                    )

                variability, conflict, information, weights = compute_critic_weights(sampled_values, config.eps, backend)
                weights_device = backend.to_device(weights)

                raw_min = np.inf
                raw_max = -np.inf
                for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                    stack_values = _stack_cache_arrays(cache_reader, specs, window)
                    valid = np.all(np.isfinite(stack_values), axis=0)
                    if np.any(valid):
                        stack_device = backend.to_device(stack_values)
                        valid_device = backend.from_bool_mask(valid)
                        weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                        weighted_cpu = backend.to_cpu(weighted)
                        raw_min = min(raw_min, float(np.min(weighted_cpu)))
                        raw_max = max(raw_max, float(np.max(weighted_cpu)))
                    raw_progress.update(window_idx)

                profile = build_output_profile(reference, config)
                output_path = output_dir / f"{config.summary_name(group)}_norm.tif"
                norm_min = np.inf
                norm_max = -np.inf
                with open_output_dataset(output_path, profile) as writer:
                    for window_idx, (_, window) in enumerate(iter_windows(reference, config.processing_tile_size), start=1):
                        stack_values = _stack_cache_arrays(cache_reader, specs, window)
                        valid = np.all(np.isfinite(stack_values), axis=0)
                        output = np.full(valid.shape, config.nodata_output, dtype=np.float32)
                        if np.any(valid):
                            stack_device = backend.to_device(stack_values)
                            valid_device = backend.from_bool_mask(valid)
                            weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                            if raw_max - raw_min <= config.eps:
                                normalized = backend.zeros_like(weighted)
                            else:
                                normalized = backend.astype_float32(
                                    (weighted - raw_min) / backend.xp.float32(raw_max - raw_min)
                                )
                            normalized_cpu = backend.to_cpu(normalized)
                            output[valid] = normalized_cpu
                            norm_min = min(norm_min, float(np.min(normalized_cpu)))
                            norm_max = max(norm_max, float(np.max(normalized_cpu)))
                        writer.write(output, 1, window=window)
                        write_progress.update(window_idx)

    rows = [
        {
            "group": group,
            "index_name": spec.full_name,
            "abbreviation": spec.abbr,
            "direction": direction_map(specs)[spec.abbr],
            "variability": float(variability[idx]),
            "conflict": float(conflict[idx]),
            "information": float(information[idx]),
            "weight": float(weights[idx]),
        }
        for idx, spec in enumerate(specs)
    ]

    report_path = report_dir / f"{group}_critic_weights.csv"
    json_path = report_dir / f"{group}_critic_weights.json"
    ensure_parent(report_path)
    pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")

    payload = {
        "group": group,
        "summary_name": config.summary_name(group),
        "input_paths": [str(path) for path in input_paths] if input_paths else _cache_input_paths(config, group),
        "directions": direction_map(specs),
        "sample_size_requested": config.sample_size,
        "sample_size_actual": int(sampled_values.shape[0]),
        "shared_valid_pixel_count": total_valid,
        "random_seed": config.random_seed,
        "raw_min": None if np.isinf(raw_min) else float(raw_min),
        "raw_max": None if np.isinf(raw_max) else float(raw_max),
        "norm_min": None if np.isinf(norm_min) else float(norm_min),
        "norm_max": None if np.isinf(norm_max) else float(norm_max),
        "weights": rows,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_manifest(config, group, payload)
    logger.info("Layer2 completed for %s. Output=%s", group, output_path)
    return {
        "sample_size_actual": float(sampled_values.shape[0]),
        "raw_min": float(raw_min),
        "raw_max": float(raw_max),
        "norm_min": float(norm_min),
        "norm_max": float(norm_max),
    }


def _write_collection_layer2_manifest(config: PipelineConfig, group: str, payload: dict) -> None:
    manifest_path = config.manifest_dir() / f"{group}_layer2_collection_manifest.json"
    ensure_parent(manifest_path)
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def synthesize_group_collection(
    config: PipelineConfig,
    group: str,
    input_paths: tuple[Path, ...],
    logger: logging.Logger,
) -> dict[str, float]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    specs = _group_specs(config, group)
    report_dir = config.layer2_report_dir()
    report_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Layer2 global-consistent collection start for %s with %s tiles backend=%s normalized_cache_backend=%s",
        group,
        len(input_paths),
        backend.name,
        config.normalized_cache_backend,
    )

    rng = np.random.default_rng(config.random_seed)
    sampled_keys: np.ndarray | None = None
    sampled_values: np.ndarray | None = None
    total_valid = 0

    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        if tile_config.normalized_cache_backend == "float32_tif":
            input_paths_tile = _input_paths(tile_config, group)
            with ExitStack() as stack:
                datasets = [stack.enter_context(rasterio.open(path)) for path in input_paths_tile]
                assert_aligned_rasters(datasets, f"{group} CRITIC alignment")
                reference = datasets[0]
                total_windows = sum(1 for _ in iter_windows(reference, tile_config.processing_tile_size))
                progress = ProgressTracker(
                    logger,
                    f"Layer2 {group} {tile_config.input_stem} global sample pass",
                    total_windows,
                    tile_config.window_log_interval,
                )
                for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                    stack_values = _stack_arrays(datasets, specs, window)
                    valid = np.all(np.isfinite(stack_values), axis=0)
                    flat_values = stack_values[:, valid].T.astype(np.float32, copy=False)
                    total_valid += int(flat_values.shape[0])
                    if flat_values.size:
                        sampled_keys, sampled_values = _reservoir_update(
                            sampled_keys,
                            sampled_values,
                            flat_values,
                            tile_config.sample_size,
                            rng,
                        )
                    progress.update(window_idx)
        else:
            with ExitStack() as stack:
                cache_reader = open_cache_reader_with_stack(tile_config, group, stack)
                with rasterio.open(tile_config.input_path) as reference:
                    total_windows = sum(1 for _ in iter_windows(reference, tile_config.processing_tile_size))
                    progress = ProgressTracker(
                        logger,
                        f"Layer2 {group} {tile_config.input_stem} global sample pass",
                        total_windows,
                        tile_config.window_log_interval,
                    )
                    for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                        stack_values = _stack_cache_arrays(cache_reader, specs, window)
                        valid = np.all(np.isfinite(stack_values), axis=0)
                        flat_values = stack_values[:, valid].T.astype(np.float32, copy=False)
                        total_valid += int(flat_values.shape[0])
                        if flat_values.size:
                            sampled_keys, sampled_values = _reservoir_update(
                                sampled_keys,
                                sampled_values,
                                flat_values,
                                tile_config.sample_size,
                                rng,
                            )
                        progress.update(window_idx)

    if sampled_values is None or sampled_values.shape[0] == 0:
        raise ValueError(f"{group} has no valid shared pixels for global CRITIC.")
    if sampled_values.shape[0] < config.sample_size:
        logger.warning(
            "%s global sample pool smaller than requested: requested=%s actual=%s",
            group,
            config.sample_size,
            sampled_values.shape[0],
        )

    variability, conflict, information, weights = compute_critic_weights(sampled_values, config.eps, backend)
    weights_device = backend.to_device(weights)

    raw_min = np.inf
    raw_max = -np.inf
    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        if tile_config.normalized_cache_backend == "float32_tif":
            input_paths_tile = _input_paths(tile_config, group)
            with ExitStack() as stack:
                datasets = [stack.enter_context(rasterio.open(path)) for path in input_paths_tile]
                reference = datasets[0]
                total_windows = sum(1 for _ in iter_windows(reference, tile_config.processing_tile_size))
                progress = ProgressTracker(
                    logger,
                    f"Layer2 {group} {tile_config.input_stem} global raw pass",
                    total_windows,
                    tile_config.window_log_interval,
                )
                for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                    stack_values = _stack_arrays(datasets, specs, window)
                    valid = np.all(np.isfinite(stack_values), axis=0)
                    if np.any(valid):
                        stack_device = backend.to_device(stack_values)
                        valid_device = backend.from_bool_mask(valid)
                        weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                        weighted_cpu = backend.to_cpu(weighted)
                        raw_min = min(raw_min, float(np.min(weighted_cpu)))
                        raw_max = max(raw_max, float(np.max(weighted_cpu)))
                    progress.update(window_idx)
        else:
            with ExitStack() as stack:
                cache_reader = open_cache_reader_with_stack(tile_config, group, stack)
                with rasterio.open(tile_config.input_path) as reference:
                    total_windows = sum(1 for _ in iter_windows(reference, tile_config.processing_tile_size))
                    progress = ProgressTracker(
                        logger,
                        f"Layer2 {group} {tile_config.input_stem} global raw pass",
                        total_windows,
                        tile_config.window_log_interval,
                    )
                    for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                        stack_values = _stack_cache_arrays(cache_reader, specs, window)
                        valid = np.all(np.isfinite(stack_values), axis=0)
                        if np.any(valid):
                            stack_device = backend.to_device(stack_values)
                            valid_device = backend.from_bool_mask(valid)
                            weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                            weighted_cpu = backend.to_cpu(weighted)
                            raw_min = min(raw_min, float(np.min(weighted_cpu)))
                            raw_max = max(raw_max, float(np.max(weighted_cpu)))
                        progress.update(window_idx)

    tile_summaries = []
    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        output_dir = tile_config.layer2_group_dir(group)
        output_dir.mkdir(parents=True, exist_ok=True)
        norm_min = np.inf
        norm_max = -np.inf
        with rasterio.open(tile_config.input_path) as reference:
            profile = build_output_profile(reference, tile_config)
            output_path = output_dir / f"{tile_config.summary_name(group)}_norm.tif"
            total_windows = sum(1 for _ in iter_windows(reference, tile_config.processing_tile_size))
            progress = ProgressTracker(
                logger,
                f"Layer2 {group} {tile_config.input_stem} global write pass",
                total_windows,
                tile_config.window_log_interval,
            )
            if tile_config.normalized_cache_backend == "float32_tif":
                input_paths_tile = _input_paths(tile_config, group)
                with ExitStack() as stack:
                    datasets = [stack.enter_context(rasterio.open(path)) for path in input_paths_tile]
                    with open_output_dataset(output_path, profile) as writer:
                        for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                            stack_values = _stack_arrays(datasets, specs, window)
                            valid = np.all(np.isfinite(stack_values), axis=0)
                            output = np.full(valid.shape, tile_config.nodata_output, dtype=np.float32)
                            if np.any(valid):
                                stack_device = backend.to_device(stack_values)
                                valid_device = backend.from_bool_mask(valid)
                                weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                                if raw_max - raw_min <= tile_config.eps:
                                    normalized = backend.zeros_like(weighted)
                                else:
                                    normalized = backend.astype_float32(
                                        (weighted - raw_min) / backend.xp.float32(raw_max - raw_min)
                                    )
                                normalized_cpu = backend.to_cpu(normalized)
                                output[valid] = normalized_cpu
                                norm_min = min(norm_min, float(np.min(normalized_cpu)))
                                norm_max = max(norm_max, float(np.max(normalized_cpu)))
                            writer.write(output, 1, window=window)
                            progress.update(window_idx)
            else:
                with ExitStack() as stack:
                    cache_reader = open_cache_reader_with_stack(tile_config, group, stack)
                    with open_output_dataset(output_path, profile) as writer:
                        for window_idx, (_, window) in enumerate(iter_windows(reference, tile_config.processing_tile_size), start=1):
                            stack_values = _stack_cache_arrays(cache_reader, specs, window)
                            valid = np.all(np.isfinite(stack_values), axis=0)
                            output = np.full(valid.shape, tile_config.nodata_output, dtype=np.float32)
                            if np.any(valid):
                                stack_device = backend.to_device(stack_values)
                                valid_device = backend.from_bool_mask(valid)
                                weighted = backend.tensordot(weights_device, stack_device[:, valid_device])
                                if raw_max - raw_min <= tile_config.eps:
                                    normalized = backend.zeros_like(weighted)
                                else:
                                    normalized = backend.astype_float32(
                                        (weighted - raw_min) / backend.xp.float32(raw_max - raw_min)
                                    )
                                normalized_cpu = backend.to_cpu(normalized)
                                output[valid] = normalized_cpu
                                norm_min = min(norm_min, float(np.min(normalized_cpu)))
                                norm_max = max(norm_max, float(np.max(normalized_cpu)))
                            writer.write(output, 1, window=window)
                            progress.update(window_idx)
        tile_summaries.append(
            {
                "tile": tile_config.input_stem,
                "input_path": str(tile_path),
                "output_path": str(output_path),
                "norm_min": None if np.isinf(norm_min) else float(norm_min),
                "norm_max": None if np.isinf(norm_max) else float(norm_max),
            }
        )

    rows = [
        {
            "group": group,
            "index_name": spec.full_name,
            "abbreviation": spec.abbr,
            "variability": float(variability[idx]),
            "conflict": float(conflict[idx]),
            "information": float(information[idx]),
            "weight": float(weights[idx]),
        }
        for idx, spec in enumerate(specs)
    ]

    report_path = report_dir / f"{group}_critic_weights.csv"
    json_path = report_dir / f"{group}_critic_weights.json"
    ensure_parent(report_path)
    pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")
    payload = {
        "group": group,
        "summary_name": config.summary_name(group),
        "input_paths": [str(path) for path in input_paths] if config.normalized_cache_backend == "float32_tif" else _collection_cache_input_paths(config, group, input_paths),
        "directions": direction_map(specs),
        "sample_size_requested": config.sample_size,
        "sample_size_actual": int(sampled_values.shape[0]),
        "shared_valid_pixel_count": total_valid,
        "random_seed": config.random_seed,
        "raw_min": None if np.isinf(raw_min) else float(raw_min),
        "raw_max": None if np.isinf(raw_max) else float(raw_max),
        "norm_min": 0.0 if not np.isinf(raw_min) else None,
        "norm_max": 1.0 if not np.isinf(raw_max) else None,
        "weights": rows,
        "tiles": tile_summaries,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_collection_layer2_manifest(config, group, payload)
    logger.info("Layer2 global-consistent collection completed for %s. Report=%s", group, report_path)
    return {
        "sample_size_actual": float(sampled_values.shape[0]),
        "raw_min": float(raw_min),
        "raw_max": float(raw_max),
        "norm_min": 0.0,
        "norm_max": 1.0,
    }
