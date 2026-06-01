from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

DEFAULT_BAND_MAPPING = {
    1: "B",
    2: "G",
    3: "R",
    4: "NIR",
    5: "SWIR1",
    6: "SWIR2",
}

DEFAULT_SUMMARY_NAMES = {
    "B1": "CSI",
    "B2": "CSOIL",
    "B3": "CVEG",
}

DEFAULT_LAYOUT = {
    "layer1": "layer1",
    "layer2": "layer2",
    "reports": "reports",
    "manifests": "manifests",
}


def _default_run_name() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass(slots=True)
class PipelineConfig:
    input_path: Path
    formula_config_path: Path
    output_root: Path = Path("output")
    log_path: Path = Path("ecomonitor.log")
    run_name: str = field(default_factory=_default_run_name)
    input_collection_mode: Literal["single", "directory", "manifest"] = "single"
    input_glob: str = "*.tif"
    input_manifest_path: Path | None = None
    collection_consistency: Literal["tile", "global"] = "global"
    enabled_groups: tuple[str, ...] | None = None
    input_value_mode: Literal["reflectance", "uint16"] = "reflectance"
    compute_backend: Literal["numpy", "cupy"] = "numpy"
    cpu_formula_engine: Literal["auto", "numpy", "numexpr"] = "auto"
    gpu_device_id: int = 0
    numexpr_threads: int | None = None
    gdal_num_threads: str | None = "ALL_CPUS"
    gdal_cachemax_mb: int | None = 1024
    band_mapping: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_BAND_MAPPING))
    uint16_scale: float = 0.0000275
    uint16_offset: float = -0.2
    nodata_output: float = -9999.0
    eps: float = 1e-6
    clip_percentiles: tuple[float, float] = (0.5, 99.5)
    percentile_method: Literal["histogram", "sample"] = "sample"
    percentile_bins: int = 4096
    percentile_sample_size: int = 300_000
    percentile_sample_key_dtype: Literal["float32", "float64"] = "float64"
    percentile_sample_mode: Literal["topk", "legacy_duplicate"] = "topk"
    apply_clip_before_normalization: bool = False
    fallback_to_raw_minmax: bool = True
    sample_size: int = 100_000
    random_seed: int = 42
    window_log_interval: int = 500
    layer1_execution_mode: Literal["per_group", "per_index", "group_batch", "shared_multi_group_batch"] = "group_batch"
    processing_tile_size: int | None = 1024
    normalized_cache_backend: Literal["float32_tif", "uint16_tif", "zarr_uint16", "multiband_uint16_tif"] = "float32_tif"
    export_float32_outputs: bool = True
    warning_invalid_ratio: float = 0.5
    output_dtype: str = "float32"
    output_compress: str = "LZW"
    output_predictor: int | None = None
    output_tiled: bool = True
    output_bigtiff: str = "IF_SAFER"
    output_blockxsize: int | None = 2048
    output_blockysize: int | None = 2048
    cache_compress: str = "LZW"
    cache_predictor: int | None = 2
    cache_tiled: bool = True
    cache_bigtiff: str = "IF_SAFER"
    cache_blockxsize: int | None = 2048
    cache_blockysize: int | None = 2048
    quantized_valid_max: int = 62500
    quantized_nodata: int = 65525
    zarr_chunk_size: int = 256
    summary_names: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SUMMARY_NAMES))
    layout: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_LAYOUT))

    @property
    def input_stem(self) -> str:
        return self.input_path.stem

    def alias_to_band_index(self) -> dict[str, int]:
        return {alias: index for index, alias in self.band_mapping.items()}

    def layer1_group_dir(self, group: str) -> Path:
        return self.output_root / self.layout["layer1"] / self.input_stem / self.run_name / group

    def layer2_group_dir(self, group: str) -> Path:
        return self.output_root / self.layout["layer2"] / self.input_stem / self.run_name / group

    def layer1_report_dir(self) -> Path:
        return self.output_root / self.layout["reports"] / self.layout["layer1"] / self.input_stem / self.run_name

    def layer2_report_dir(self) -> Path:
        return self.output_root / self.layout["reports"] / self.layout["layer2"] / self.input_stem / self.run_name

    def manifest_dir(self) -> Path:
        return self.output_root / self.layout["manifests"] / self.input_stem / self.run_name

    def layer1_cache_path(self, group: str) -> Path:
        return self.layer1_group_dir(group) / f"{group}_norm_cache.zarr"

    def quantized_cache_path(self, group: str, abbr: str) -> Path:
        return self.layer1_group_dir(group) / f"{abbr}_norm_q.tif"

    def multiband_cache_path(self, group: str) -> Path:
        return self.layer1_group_dir(group) / f"{group}_norm_stack_q.tif"

    def summary_name(self, group: str) -> str:
        return self.summary_names[group]

    def resolve_input_paths(self) -> tuple[Path, ...]:
        if self.input_collection_mode == "single":
            return (self.input_path,)
        if self.input_collection_mode == "directory":
            if not self.input_path.exists():
                raise FileNotFoundError(f"Input directory not found: {self.input_path}")
            paths = tuple(sorted(path for path in self.input_path.glob(self.input_glob) if path.is_file()))
            if not paths:
                raise FileNotFoundError(f"No input rasters matched {self.input_glob!r} in {self.input_path}")
            return paths
        if self.input_collection_mode == "manifest":
            if self.input_manifest_path is None:
                raise ValueError("input_collection_mode='manifest' requires input_manifest_path.")
            if not self.input_manifest_path.exists():
                raise FileNotFoundError(f"Input manifest not found: {self.input_manifest_path}")
            items = []
            for line in self.input_manifest_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                items.append(Path(stripped))
            if not items:
                raise FileNotFoundError(f"No valid input rasters listed in manifest: {self.input_manifest_path}")
            return tuple(items)
        raise ValueError(f"Unsupported input_collection_mode: {self.input_collection_mode}")

    def with_input_path(self, input_path: Path) -> "PipelineConfig":
        return replace(self, input_path=input_path, input_collection_mode="single", input_manifest_path=None)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(config_path: Path) -> PipelineConfig:
    payload = _load_json(config_path)
    payload["input_path"] = Path(payload["input_path"])
    payload["formula_config_path"] = Path(payload["formula_config_path"])
    payload["output_root"] = Path(payload.get("output_root", "output"))
    payload["log_path"] = Path(payload.get("log_path", "ecomonitor.log"))
    if payload.get("input_manifest_path") is not None:
        payload["input_manifest_path"] = Path(payload["input_manifest_path"])
    if "band_mapping" in payload:
        payload["band_mapping"] = {int(key): value for key, value in payload["band_mapping"].items()}
    if "clip_percentiles" in payload:
        payload["clip_percentiles"] = tuple(payload["clip_percentiles"])
    if "enabled_groups" in payload and payload["enabled_groups"] is not None:
        payload["enabled_groups"] = tuple(payload["enabled_groups"])
    return PipelineConfig(**payload)
