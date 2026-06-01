from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import zarr
from affine import Affine
from rasterio.windows import Window

from salinity_risk.config import PipelineConfig
from salinity_risk.core.formulas import FormulaSpec, load_formula_specs
from salinity_risk.io.raster_io import (
    build_output_profile,
    build_quantized_cache_profile,
    ensure_parent,
    iter_windows,
    open_output_dataset_for_resume,
)


def _transform_to_list(transform: Affine) -> list[float]:
    return [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f]


def _transform_from_list(values: list[float]) -> Affine:
    return Affine(*values)


def quantize_normalized(values: np.ndarray, config: PipelineConfig) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    encoded = np.rint(clipped * np.float32(config.quantized_valid_max)).astype(np.uint16, copy=False)
    return encoded


def dequantize_normalized(values: np.ndarray, config: PipelineConfig) -> np.ndarray:
    out = values.astype(np.float32, copy=False)
    valid = values != np.uint16(config.quantized_nodata)
    decoded = np.full(values.shape, np.nan, dtype=np.float32)
    decoded[valid] = out[valid] / np.float32(config.quantized_valid_max)
    return decoded


def decode_clipped_raw(values: np.ndarray, lower: float, upper: float, config: PipelineConfig) -> np.ndarray:
    normalized = dequantize_normalized(values, config)
    valid = np.isfinite(normalized)
    decoded = np.full(values.shape, np.nan, dtype=np.float32)
    if np.any(valid):
        decoded[valid] = (normalized[valid] * np.float32(upper - lower)) + np.float32(lower)
    return decoded


def create_group_cache(
    config: PipelineConfig,
    group: str,
    specs: tuple[FormulaSpec, ...],
    height: int,
    width: int,
    crs: str | None,
    transform: Affine,
) -> zarr.Group:
    cache_path = config.layer1_cache_path(group)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(cache_path), mode="a")
    root.attrs.update(
        {
            "group": group,
            "input_path": str(config.input_path),
            "run_name": config.run_name,
            "height": height,
            "width": width,
            "crs": crs,
            "transform": _transform_to_list(transform),
            "quantized_valid_max": config.quantized_valid_max,
            "quantized_nodata": config.quantized_nodata,
        }
    )
    chunk = config.zarr_chunk_size
    for spec in specs:
        if spec.abbr in root:
            continue
        dataset = root.create_array(
            spec.abbr,
            shape=(height, width),
            chunks=(chunk, chunk),
            dtype=np.uint16,
            fill_value=np.uint16(config.quantized_nodata),
            overwrite=False,
        )
        dataset.attrs.update(
            {
                "index_name": spec.full_name,
                "expression": spec.expression,
                "required_bands": list(spec.required_bands),
                "direction": spec.direction,
            }
        )
    return root


def write_quantized_tif_tags(
    dataset: rasterio.io.DatasetWriter,
    lower: float,
    upper: float,
    config: PipelineConfig,
    raw_min: float | None = None,
    raw_max: float | None = None,
    bound_source: str | None = None,
) -> None:
    dataset.update_tags(
        lower=float(lower),
        upper=float(upper),
        quantized_valid_max=int(config.quantized_valid_max),
        quantized_nodata=int(config.quantized_nodata),
    )
    extra_tags: dict[str, object] = {}
    if raw_min is not None:
        extra_tags["raw_min"] = float(raw_min)
    if raw_max is not None:
        extra_tags["raw_max"] = float(raw_max)
    if bound_source is not None:
        extra_tags["bound_source"] = bound_source
    if extra_tags:
        dataset.update_tags(**extra_tags)


def _quantize_normalized_window(normalized_window: np.ndarray, config: PipelineConfig) -> np.ndarray:
    encoded = np.full(normalized_window.shape, np.uint16(config.quantized_nodata), dtype=np.uint16)
    valid = np.isfinite(normalized_window) & (normalized_window != np.float32(config.nodata_output))
    if np.any(valid):
        encoded[valid] = quantize_normalized(normalized_window[valid], config)
    return encoded


class Layer1CacheWriter(ABC):
    def __init__(
        self,
        config: PipelineConfig,
        group: str,
        specs: tuple[FormulaSpec, ...],
        reference: rasterio.io.DatasetReader,
        output_dir: Path,
    ) -> None:
        self.config = config
        self.group = group
        self.specs = specs
        self.reference = reference
        self.output_dir = output_dir

    @abstractmethod
    def prepare_index(
        self,
        abbr: str,
        lower: float,
        upper: float,
        raw_min: float,
        raw_max: float,
        bound_source: str,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def write_window(self, abbr: str, window: Window, normalized_window: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def output_paths(self) -> list[str]:
        raise NotImplementedError


class Float32TifLayer1Writer(Layer1CacheWriter):
    def __init__(
        self,
        config: PipelineConfig,
        group: str,
        specs: tuple[FormulaSpec, ...],
        reference: rasterio.io.DatasetReader,
        output_dir: Path,
        stack: ExitStack,
    ) -> None:
        super().__init__(config, group, specs, reference, output_dir)
        profile = build_output_profile(reference, config)
        self.writers = {
            spec.abbr: stack.enter_context(open_output_dataset_for_resume(output_dir / f"{spec.abbr}_norm.tif", profile))
            for spec in specs
        }

    def prepare_index(
        self,
        abbr: str,
        lower: float,
        upper: float,
        raw_min: float,
        raw_max: float,
        bound_source: str,
    ) -> None:
        return None

    def write_window(self, abbr: str, window: Window, normalized_window: np.ndarray) -> None:
        self.writers[abbr].write(normalized_window.astype(np.float32, copy=False), 1, window=window)

    def output_paths(self) -> list[str]:
        return [str(writer.name) for writer in self.writers.values()]


class ZarrUint16Layer1Writer(Layer1CacheWriter):
    def __init__(
        self,
        config: PipelineConfig,
        group: str,
        specs: tuple[FormulaSpec, ...],
        reference: rasterio.io.DatasetReader,
        output_dir: Path,
    ) -> None:
        super().__init__(config, group, specs, reference, output_dir)
        self.root = create_group_cache(
            config,
            group,
            specs,
            reference.height,
            reference.width,
            reference.crs.to_string() if reference.crs else None,
            reference.transform,
        )

    def prepare_index(
        self,
        abbr: str,
        lower: float,
        upper: float,
        raw_min: float,
        raw_max: float,
        bound_source: str,
    ) -> None:
        set_dataset_scaling(self.root, abbr, lower, upper)

    def write_window(self, abbr: str, window: Window, normalized_window: np.ndarray) -> None:
        encoded = _quantize_normalized_window(normalized_window, self.config)
        write_group_cache_window(self.root, abbr, window, encoded, self.config)

    def output_paths(self) -> list[str]:
        return [str(self.config.layer1_cache_path(self.group))]


class QuantizedTifLayer1Writer(Layer1CacheWriter):
    def __init__(
        self,
        config: PipelineConfig,
        group: str,
        specs: tuple[FormulaSpec, ...],
        reference: rasterio.io.DatasetReader,
        output_dir: Path,
        stack: ExitStack,
    ) -> None:
        super().__init__(config, group, specs, reference, output_dir)
        self.writers = open_quantized_tif_writers(config, group, specs, reference, stack)

    def prepare_index(
        self,
        abbr: str,
        lower: float,
        upper: float,
        raw_min: float,
        raw_max: float,
        bound_source: str,
    ) -> None:
        write_quantized_tif_tags(self.writers[abbr], lower, upper, self.config, raw_min, raw_max, bound_source)

    def write_window(self, abbr: str, window: Window, normalized_window: np.ndarray) -> None:
        encoded = _quantize_normalized_window(normalized_window, self.config)
        self.writers[abbr].write(encoded, 1, window=window)

    def output_paths(self) -> list[str]:
        return [str(self.config.quantized_cache_path(self.group, spec.abbr)) for spec in self.specs]


class MultiBandQuantizedTifLayer1Writer(Layer1CacheWriter):
    def __init__(
        self,
        config: PipelineConfig,
        group: str,
        specs: tuple[FormulaSpec, ...],
        reference: rasterio.io.DatasetReader,
        output_dir: Path,
        stack: ExitStack,
    ) -> None:
        super().__init__(config, group, specs, reference, output_dir)
        profile = build_quantized_cache_profile(reference, config, count=len(specs))
        self.path = config.multiband_cache_path(group)
        self.dataset = stack.enter_context(open_output_dataset_for_resume(self.path, profile))
        self.band_map = {spec.abbr: index for index, spec in enumerate(specs, start=1)}

    def prepare_index(
        self,
        abbr: str,
        lower: float,
        upper: float,
        raw_min: float,
        raw_max: float,
        bound_source: str,
    ) -> None:
        band_index = self.band_map[abbr]
        spec = next(spec for spec in self.specs if spec.abbr == abbr)
        self.dataset.set_band_description(band_index, abbr)
        self.dataset.update_tags(
            bidx=band_index,
            abbreviation=abbr,
            index_name=spec.full_name,
            expression=spec.expression,
            required_bands=",".join(spec.required_bands),
        )
        write_quantized_tif_tags(self.dataset, lower, upper, self.config, raw_min, raw_max, bound_source)
        self.dataset.update_tags(bidx=band_index, lower=float(lower), upper=float(upper))
        if raw_min is not None:
            self.dataset.update_tags(bidx=band_index, raw_min=float(raw_min))
        if raw_max is not None:
            self.dataset.update_tags(bidx=band_index, raw_max=float(raw_max))
        if bound_source is not None:
            self.dataset.update_tags(bidx=band_index, bound_source=bound_source)

    def write_window(self, abbr: str, window: Window, normalized_window: np.ndarray) -> None:
        encoded = _quantize_normalized_window(normalized_window, self.config)
        self.dataset.write(encoded, self.band_map[abbr], window=window)

    def output_paths(self) -> list[str]:
        return [str(self.path)]


def open_layer1_cache_writer(
    config: PipelineConfig,
    group: str,
    specs: tuple[FormulaSpec, ...],
    reference: rasterio.io.DatasetReader,
    output_dir: Path,
    stack: ExitStack,
) -> Layer1CacheWriter:
    if config.normalized_cache_backend == "float32_tif":
        return Float32TifLayer1Writer(config, group, specs, reference, output_dir, stack)
    if config.normalized_cache_backend == "zarr_uint16":
        return ZarrUint16Layer1Writer(config, group, specs, reference, output_dir)
    if config.normalized_cache_backend == "multiband_uint16_tif":
        return MultiBandQuantizedTifLayer1Writer(config, group, specs, reference, output_dir, stack)
    return QuantizedTifLayer1Writer(config, group, specs, reference, output_dir, stack)


def open_quantized_tif_writers(
    config: PipelineConfig,
    group: str,
    specs: tuple[FormulaSpec, ...],
    reference: rasterio.io.DatasetReader,
    stack: ExitStack,
) -> dict[str, rasterio.io.DatasetWriter]:
    profile = build_quantized_cache_profile(reference, config)
    return {
        spec.abbr: stack.enter_context(open_output_dataset_for_resume(config.quantized_cache_path(group, spec.abbr), profile))
        for spec in specs
    }


def open_group_cache(config: PipelineConfig, group: str) -> zarr.Group:
    cache_path = config.layer1_cache_path(group)
    if not cache_path.exists():
        raise FileNotFoundError(f"Normalized cache not found: {cache_path}")
    return zarr.open_group(str(cache_path), mode="r+")


def write_group_cache_window(root: zarr.Group, abbr: str, window: Window, values: np.ndarray, config: PipelineConfig) -> None:
    dataset = root[abbr]
    row_start = int(window.row_off)
    row_stop = row_start + int(window.height)
    col_start = int(window.col_off)
    col_stop = col_start + int(window.width)
    dataset[row_start:row_stop, col_start:col_stop] = values.astype(np.uint16, copy=False)


def set_dataset_scaling(root: zarr.Group, abbr: str, lower: float, upper: float) -> None:
    dataset = root[abbr]
    dataset.attrs["lower"] = float(lower)
    dataset.attrs["upper"] = float(upper)


@dataclass(slots=True)
class NormalizedCacheReader:
    config: PipelineConfig
    group_name: str
    root: zarr.Group

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.root.attrs["height"]), int(self.root.attrs["width"])

    @property
    def crs(self) -> str | None:
        return self.root.attrs.get("crs")

    @property
    def transform(self) -> Affine:
        return _transform_from_list(list(self.root.attrs["transform"]))

    def read_normalized_window(self, abbr: str, window: Window) -> np.ndarray:
        row_start = int(window.row_off)
        row_stop = row_start + int(window.height)
        col_start = int(window.col_off)
        col_stop = col_start + int(window.width)
        encoded = self.root[abbr][row_start:row_stop, col_start:col_stop]
        return dequantize_normalized(np.asarray(encoded, dtype=np.uint16), self.config)

    def read_clipped_raw_window(self, abbr: str, window: Window) -> np.ndarray:
        dataset = self.root[abbr]
        lower = float(dataset.attrs["lower"])
        upper = float(dataset.attrs["upper"])
        row_start = int(window.row_off)
        row_stop = row_start + int(window.height)
        col_start = int(window.col_off)
        col_stop = col_start + int(window.width)
        encoded = np.asarray(dataset[row_start:row_stop, col_start:col_stop], dtype=np.uint16)
        return decode_clipped_raw(encoded, lower, upper, self.config)

    def read_stack_window(self, abbrs: list[str], window: Window) -> np.ndarray:
        arrays = [self.read_normalized_window(abbr, window) for abbr in abbrs]
        return np.stack(arrays, axis=0).astype(np.float32, copy=False)

    def input_paths(self) -> list[str]:
        return [str(self.config.layer1_cache_path(self.group_name))]

    def close(self) -> None:
        return None


@dataclass(slots=True)
class QuantizedTifCacheReader:
    config: PipelineConfig
    group_name: str
    paths: dict[str, Path]
    shape_value: tuple[int, int]
    crs_value: str | None
    transform_value: Affine
    datasets: dict[str, rasterio.io.DatasetReader] | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.shape_value

    @property
    def crs(self) -> str | None:
        return self.crs_value

    @property
    def transform(self) -> Affine:
        return self.transform_value

    def read_normalized_window(self, abbr: str, window: Window) -> np.ndarray:
        dataset = self.datasets.get(abbr) if self.datasets is not None else None
        if dataset is None:
            with rasterio.open(self.paths[abbr]) as dataset:
                encoded = dataset.read(1, window=window).astype(np.uint16, copy=False)
        else:
            encoded = dataset.read(1, window=window).astype(np.uint16, copy=False)
        return dequantize_normalized(encoded, self.config)

    def read_clipped_raw_window(self, abbr: str, window: Window) -> np.ndarray:
        dataset = self.datasets.get(abbr) if self.datasets is not None else None
        if dataset is None:
            with rasterio.open(self.paths[abbr]) as dataset:
                encoded = dataset.read(1, window=window).astype(np.uint16, copy=False)
                tags = dataset.tags()
        else:
            encoded = dataset.read(1, window=window).astype(np.uint16, copy=False)
            tags = dataset.tags()
        return decode_clipped_raw(encoded, float(tags["lower"]), float(tags["upper"]), self.config)

    def read_stack_window(self, abbrs: list[str], window: Window) -> np.ndarray:
        arrays = [self.read_normalized_window(abbr, window) for abbr in abbrs]
        return np.stack(arrays, axis=0).astype(np.float32, copy=False)

    def input_paths(self) -> list[str]:
        return [str(path) for path in self.paths.values()]


@dataclass(slots=True)
class MultiBandQuantizedTifCacheReader:
    config: PipelineConfig
    group_name: str
    path: Path
    band_map: dict[str, int]
    shape_value: tuple[int, int]
    crs_value: str | None
    transform_value: Affine
    dataset: rasterio.io.DatasetReader | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.shape_value

    @property
    def crs(self) -> str | None:
        return self.crs_value

    @property
    def transform(self) -> Affine:
        return self.transform_value

    def read_normalized_window(self, abbr: str, window: Window) -> np.ndarray:
        if self.dataset is None:
            with rasterio.open(self.path) as dataset:
                encoded = dataset.read(self.band_map[abbr], window=window).astype(np.uint16, copy=False)
        else:
            encoded = self.dataset.read(self.band_map[abbr], window=window).astype(np.uint16, copy=False)
        return dequantize_normalized(encoded, self.config)

    def read_clipped_raw_window(self, abbr: str, window: Window) -> np.ndarray:
        if self.dataset is None:
            with rasterio.open(self.path) as dataset:
                encoded = dataset.read(self.band_map[abbr], window=window).astype(np.uint16, copy=False)
                tags = dataset.tags(self.band_map[abbr])
        else:
            encoded = self.dataset.read(self.band_map[abbr], window=window).astype(np.uint16, copy=False)
            tags = self.dataset.tags(self.band_map[abbr])
        return decode_clipped_raw(encoded, float(tags["lower"]), float(tags["upper"]), self.config)

    def read_stack_window(self, abbrs: list[str], window: Window) -> np.ndarray:
        indexes = [self.band_map[abbr] for abbr in abbrs]
        if self.dataset is None:
            with rasterio.open(self.path) as dataset:
                encoded = dataset.read(indexes, window=window).astype(np.uint16, copy=False)
        else:
            encoded = self.dataset.read(indexes, window=window).astype(np.uint16, copy=False)
        return dequantize_normalized(encoded, self.config)

    def input_paths(self) -> list[str]:
        return [str(self.path)]


def open_cache_reader(config: PipelineConfig, group: str):
    if config.normalized_cache_backend == "zarr_uint16":
        return NormalizedCacheReader(config=config, group_name=group, root=zarr.open_group(str(config.layer1_cache_path(group)), mode="r"))

    if config.normalized_cache_backend == "multiband_uint16_tif":
        specs = load_formula_specs(config.formula_config_path)[group]
        path = config.multiband_cache_path(group)
        if not path.exists():
            raise FileNotFoundError(f"Multiband quantized cache not found: {path}")
        with rasterio.open(path) as dataset:
            shape = (dataset.height, dataset.width)
            crs = dataset.crs.to_string() if dataset.crs else None
            transform = dataset.transform
        band_map = {spec.abbr: index for index, spec in enumerate(specs, start=1)}
        return MultiBandQuantizedTifCacheReader(
            config=config,
            group_name=group,
            path=path,
            band_map=band_map,
            shape_value=shape,
            crs_value=crs,
            transform_value=transform,
        )

    specs = load_formula_specs(config.formula_config_path)[group]
    paths = {spec.abbr: config.quantized_cache_path(group, spec.abbr) for spec in specs}
    first_path = next(iter(paths.values()))
    if not first_path.exists():
        raise FileNotFoundError(f"Quantized cache not found: {first_path}")
    with rasterio.open(first_path) as dataset:
        shape = (dataset.height, dataset.width)
        crs = dataset.crs.to_string() if dataset.crs else None
        transform = dataset.transform
    return QuantizedTifCacheReader(config=config, group_name=group, paths=paths, shape_value=shape, crs_value=crs, transform_value=transform)


def open_cache_reader_with_stack(config: PipelineConfig, group: str, stack: ExitStack):
    reader = open_cache_reader(config, group)
    if isinstance(reader, QuantizedTifCacheReader):
        reader.datasets = {abbr: stack.enter_context(rasterio.open(path)) for abbr, path in reader.paths.items()}
    elif isinstance(reader, MultiBandQuantizedTifCacheReader):
        reader.dataset = stack.enter_context(rasterio.open(reader.path))
    return reader


def export_cache_dataset_to_tif(
    config: PipelineConfig,
    group: str,
    abbr: str,
    export_kind: str,
    output_path: Path,
) -> Path:
    reader = open_cache_reader(config, group)
    ensure_parent(output_path)
    profile = {
        "driver": "GTiff",
        "height": reader.shape[0],
        "width": reader.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": reader.crs,
        "transform": reader.transform,
        "nodata": config.nodata_output,
        "compress": config.output_compress.lower(),
        "tiled": config.output_tiled,
        "BIGTIFF": config.output_bigtiff,
    }
    if config.output_predictor is not None:
        profile["predictor"] = config.output_predictor
    if config.output_blockxsize is not None:
        profile["blockxsize"] = config.output_blockxsize
    if config.output_blockysize is not None:
        profile["blockysize"] = config.output_blockysize

    with rasterio.open(output_path, "w", **profile) as dst:
        with rasterio.open(config.input_path) as src:
            for _, window in iter_windows(src, config.processing_tile_size):
                if export_kind == "normalized":
                    values = reader.read_normalized_window(abbr, window)
                elif export_kind == "clipped_raw":
                    values = reader.read_clipped_raw_window(abbr, window)
                else:
                    raise ValueError(f"Unsupported export kind: {export_kind}")
                out = np.full(values.shape, config.nodata_output, dtype=np.float32)
                valid = np.isfinite(values)
                out[valid] = values[valid]
                dst.write(out, 1, window=window)
    return output_path
