from __future__ import annotations

from datetime import datetime

from .models import UiState


DEFAULT_INPUT = "input/img_htgy21_com_kongque_32bit_deflate.tif"
DEFAULT_CENTER_INPUT = "input/img_htgy21_com_kongque_32bit_deflate_center_4096.tif"
DEFAULT_FORMULA = "config/formulas.json"
DEFAULT_OUTPUT = "output"
DEFAULT_CONFIG_SAVE = "config/ui_generated_config.json"


def _base_state() -> UiState:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return UiState(
        input_path=str(DEFAULT_INPUT),
        formula_config_path=str(DEFAULT_FORMULA),
        output_root=str(DEFAULT_OUTPUT),
        log_path="output/logs/ecomonitor_ui.log",
        run_name=f"ui_run_{stamp}",
        config_save_path=str(DEFAULT_CONFIG_SAVE),
        input_value_mode="reflectance",
        compute_backend="numpy",
        cpu_formula_engine="numexpr",
        gpu_device_id=0,
        group_selection="all",
        layer1_execution_mode="group_batch",
        normalized_cache_backend="uint16_tif",
        export_float32_outputs=False,
        clip_p_low=1.0,
        clip_p_high=99.0,
        percentile_method="histogram",
        percentile_bins=4096,
        percentile_sample_size=300000,
        sample_size=100000,
        random_seed=42,
        window_log_interval=50,
        processing_tile_size=2048,
        warning_invalid_ratio=0.5,
        output_compress="DEFLATE",
        output_predictor=3,
        output_blockxsize=2048,
        output_blockysize=2048,
        cache_compress="DEFLATE",
        cache_predictor=2,
        cache_blockxsize=2048,
        cache_blockysize=2048,
        zarr_chunk_size=2048,
        uint16_scale=0.0000275,
        uint16_offset=-0.2,
    )


def default_preset() -> UiState:
    return _base_state()


def center_sample_preset() -> UiState:
    state = _base_state()
    state.input_path = str(DEFAULT_CENTER_INPUT)
    state.run_name = "center_sample_4096_ui"
    state.log_path = "output/logs/ecomonitor_center_sample_ui.log"
    state.window_log_interval = 1
    return state


def full_image_fast_preset() -> UiState:
    state = _base_state()
    state.run_name = "full_image_fast_ui"
    state.processing_tile_size = 1024
    state.output_blockxsize = 1024
    state.output_blockysize = 1024
    state.cache_blockxsize = 1024
    state.cache_blockysize = 1024
    state.window_log_interval = 100
    return state


PRESETS = {
    "全图推荐": full_image_fast_preset,
    "中心样区推荐": center_sample_preset,
    "基础默认": default_preset,
}
