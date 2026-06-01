from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from rasterio.io import DatasetReader, DatasetWriter
from rasterio.windows import Window

from salinity_risk.config import PipelineConfig


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def iter_windows(dataset: DatasetReader, tile_size: int | None = None) -> Iterable[tuple[tuple[int, int], Window]]:
    if tile_size is None:
        yield from dataset.block_windows(1)
        return
    row_idx = 0
    for row_off in range(0, dataset.height, tile_size):
        col_idx = 0
        height = min(tile_size, dataset.height - row_off)
        for col_off in range(0, dataset.width, tile_size):
            width = min(tile_size, dataset.width - col_off)
            yield (row_idx, col_idx), Window(col_off=col_off, row_off=row_off, width=width, height=height)
            col_idx += 1
        row_idx += 1


def build_output_profile(dataset: DatasetReader, config: PipelineConfig, count: int = 1) -> dict:
    profile = dataset.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(
        count=count,
        dtype=config.output_dtype,
        nodata=config.nodata_output,
        compress=config.output_compress.lower(),
        tiled=config.output_tiled,
        BIGTIFF=config.output_bigtiff,
    )
    if config.output_predictor is not None:
        profile["predictor"] = config.output_predictor
    if config.output_blockxsize is not None:
        profile["blockxsize"] = config.output_blockxsize
    if config.output_blockysize is not None:
        profile["blockysize"] = config.output_blockysize
    return profile


def build_quantized_cache_profile(dataset: DatasetReader, config: PipelineConfig, count: int = 1) -> dict:
    profile = dataset.profile.copy()
    profile.pop("blockxsize", None)
    profile.pop("blockysize", None)
    profile.update(
        count=count,
        dtype="uint16",
        nodata=config.quantized_nodata,
        compress=config.cache_compress.lower(),
        tiled=config.cache_tiled,
        BIGTIFF=config.cache_bigtiff,
    )
    if config.cache_predictor is not None:
        profile["predictor"] = config.cache_predictor
    if config.cache_blockxsize is not None:
        profile["blockxsize"] = config.cache_blockxsize
    if config.cache_blockysize is not None:
        profile["blockysize"] = config.cache_blockysize
    return profile


def open_output_dataset(output_path: Path, profile: dict) -> DatasetWriter:
    ensure_parent(output_path)
    return rasterio.open(output_path, "w", **profile)


def open_output_dataset_for_resume(output_path: Path, profile: dict) -> DatasetWriter:
    ensure_parent(output_path)
    if output_path.exists():
        return rasterio.open(output_path, "r+")
    return rasterio.open(output_path, "w", **profile)


def _to_float32(array: np.ndarray, config: PipelineConfig) -> np.ndarray:
    out = array.astype(np.float32, copy=False)
    if config.input_value_mode == "uint16":
        out = (out * np.float32(config.uint16_scale)) + np.float32(config.uint16_offset)
    return out.astype(np.float32, copy=False)


def _replace_nodata_with_nan(array: np.ndarray, dataset_nodata: float | None) -> np.ndarray:
    out = array.copy()
    invalid = ~np.isfinite(out)
    if dataset_nodata is not None:
        invalid |= out == np.float32(dataset_nodata)
    out[invalid] = np.nan
    return out


def read_alias_bands(
    dataset: DatasetReader,
    alias_to_band: dict[str, int],
    aliases: list[str],
    window: Window,
    config: PipelineConfig,
) -> dict[str, np.ndarray]:
    band_indexes = [alias_to_band[alias] for alias in aliases]
    arrays = dataset.read(band_indexes, window=window)
    bands: dict[str, np.ndarray] = {}
    for pos, alias in enumerate(aliases):
        array = _to_float32(arrays[pos], config)
        bands[alias] = _replace_nodata_with_nan(array, dataset.nodata)
    return bands


def read_single_band(dataset: DatasetReader, window: Window, nodata_to_nan: bool = True) -> np.ndarray:
    array = dataset.read(1, window=window).astype(np.float32, copy=False)
    if nodata_to_nan:
        array = _replace_nodata_with_nan(array, dataset.nodata)
    return array
