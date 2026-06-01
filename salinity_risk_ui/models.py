from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


GroupSelection = Literal["all", "B1", "B2", "B3"]


@dataclass(slots=True)
class UiState:
    input_path: str
    formula_config_path: str
    output_root: str
    log_path: str
    run_name: str
    config_save_path: str
    input_value_mode: Literal["reflectance", "uint16"]
    compute_backend: Literal["numpy", "cupy"]
    cpu_formula_engine: Literal["numexpr", "auto", "numpy"]
    gpu_device_id: int
    group_selection: GroupSelection
    layer1_execution_mode: Literal["per_index", "per_group", "group_batch", "shared_multi_group_batch"]
    normalized_cache_backend: Literal["uint16_tif", "float32_tif", "zarr_uint16", "multiband_uint16_tif"]
    export_float32_outputs: bool
    clip_p_low: float
    clip_p_high: float
    percentile_method: Literal["histogram", "sample"]
    percentile_bins: int
    percentile_sample_size: int
    sample_size: int
    random_seed: int
    window_log_interval: int
    processing_tile_size: int
    warning_invalid_ratio: float
    output_compress: Literal["DEFLATE", "LZW"]
    output_predictor: int
    output_blockxsize: int
    output_blockysize: int
    cache_compress: Literal["DEFLATE", "LZW"]
    cache_predictor: int
    cache_blockxsize: int
    cache_blockysize: int
    zarr_chunk_size: int
    uint16_scale: float
    uint16_offset: float
    quantized_valid_max: int = 62500
    quantized_nodata: int = 65525

    @property
    def config_path(self) -> Path:
        return Path(self.config_save_path)
