from __future__ import annotations

import json
from pathlib import Path

from .models import UiState


def build_pipeline_config(state: UiState) -> dict:
    return {
        "input_path": state.input_path,
        "formula_config_path": state.formula_config_path,
        "output_root": state.output_root,
        "log_path": state.log_path,
        "run_name": state.run_name,
        "input_value_mode": state.input_value_mode,
        "compute_backend": state.compute_backend,
        "cpu_formula_engine": state.cpu_formula_engine,
        "gpu_device_id": state.gpu_device_id,
        "band_mapping": {
            "1": "B",
            "2": "G",
            "3": "R",
            "4": "NIR",
            "5": "SWIR1",
            "6": "SWIR2",
        },
        "uint16_scale": state.uint16_scale,
        "uint16_offset": state.uint16_offset,
        "nodata_output": -9999.0,
        "eps": 1e-06,
        "clip_percentiles": [state.clip_p_low, state.clip_p_high],
        "percentile_method": state.percentile_method,
        "percentile_bins": state.percentile_bins,
        "percentile_sample_size": state.percentile_sample_size,
        "sample_size": state.sample_size,
        "random_seed": state.random_seed,
        "window_log_interval": state.window_log_interval,
        "layer1_execution_mode": state.layer1_execution_mode,
        "processing_tile_size": state.processing_tile_size,
        "normalized_cache_backend": state.normalized_cache_backend,
        "export_float32_outputs": state.export_float32_outputs,
        "warning_invalid_ratio": state.warning_invalid_ratio,
        "output_dtype": "float32",
        "output_compress": state.output_compress,
        "output_predictor": state.output_predictor,
        "output_tiled": True,
        "output_bigtiff": "IF_SAFER",
        "output_blockxsize": state.output_blockxsize,
        "output_blockysize": state.output_blockysize,
        "cache_compress": state.cache_compress,
        "cache_predictor": state.cache_predictor,
        "cache_tiled": True,
        "cache_bigtiff": "IF_SAFER",
        "cache_blockxsize": state.cache_blockxsize,
        "cache_blockysize": state.cache_blockysize,
        "quantized_valid_max": state.quantized_valid_max,
        "quantized_nodata": state.quantized_nodata,
        "zarr_chunk_size": state.zarr_chunk_size,
        "summary_names": {"B1": "CSI", "B2": "CSOIL", "B3": "CVEG"},
        "layout": {"layer1": "layer1", "layer2": "layer2", "reports": "reports", "manifests": "manifests"},
    }


def build_cli_commands(state: UiState) -> list[str]:
    config_path = Path(state.config_save_path)
    group = state.group_selection
    return [
        f'python -m salinity_risk.cli --config "{config_path.as_posix()}" compute-indices --group {group}',
        f'python -m salinity_risk.cli --config "{config_path.as_posix()}" synthesize-critic --group {group}',
        f'python -m salinity_risk.cli --config "{config_path.as_posix()}" export-cache --group {("B1" if group == "all" else group)} --kind normalized',
        f'python -m salinity_risk.cli --config "{config_path.as_posix()}" export-cache --group {("B1" if group == "all" else group)} --kind clipped_raw',
    ]


def save_pipeline_config(state: UiState) -> Path:
    payload = build_pipeline_config(state)
    path = Path(state.config_save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
