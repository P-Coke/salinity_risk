from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
import sys

import streamlit as st

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from salinity_risk_ui.builder import build_cli_commands, build_pipeline_config, save_pipeline_config
    from salinity_risk_ui.models import UiState
    from salinity_risk_ui.presets import PRESETS, default_preset
else:
    from .builder import build_cli_commands, build_pipeline_config, save_pipeline_config
    from .models import UiState
    from .presets import PRESETS, default_preset


def _load_preset(name: str) -> UiState:
    return PRESETS[name]()


def _state_from_form(base: UiState) -> UiState:
    return UiState(
        input_path=st.session_state["input_path"],
        formula_config_path=st.session_state["formula_config_path"],
        output_root=st.session_state["output_root"],
        log_path=st.session_state["log_path"],
        run_name=st.session_state["run_name"],
        config_save_path=st.session_state["config_save_path"],
        input_value_mode=st.session_state["input_value_mode"],
        compute_backend=st.session_state["compute_backend"],
        cpu_formula_engine=st.session_state["cpu_formula_engine"],
        gpu_device_id=int(st.session_state["gpu_device_id"]),
        group_selection=st.session_state["group_selection"],
        layer1_execution_mode=st.session_state["layer1_execution_mode"],
        normalized_cache_backend=st.session_state["normalized_cache_backend"],
        export_float32_outputs=bool(st.session_state["export_float32_outputs"]),
        clip_p_low=float(st.session_state["clip_p_low"]),
        clip_p_high=float(st.session_state["clip_p_high"]),
        percentile_method=st.session_state["percentile_method"],
        percentile_bins=int(st.session_state["percentile_bins"]),
        percentile_sample_size=int(st.session_state["percentile_sample_size"]),
        sample_size=int(st.session_state["sample_size"]),
        random_seed=int(st.session_state["random_seed"]),
        window_log_interval=int(st.session_state["window_log_interval"]),
        processing_tile_size=int(st.session_state["processing_tile_size"]),
        warning_invalid_ratio=float(st.session_state["warning_invalid_ratio"]),
        output_compress=st.session_state["output_compress"],
        output_predictor=int(st.session_state["output_predictor"]),
        output_blockxsize=int(st.session_state["output_blockxsize"]),
        output_blockysize=int(st.session_state["output_blockysize"]),
        cache_compress=st.session_state["cache_compress"],
        cache_predictor=int(st.session_state["cache_predictor"]),
        cache_blockxsize=int(st.session_state["cache_blockxsize"]),
        cache_blockysize=int(st.session_state["cache_blockysize"]),
        zarr_chunk_size=int(st.session_state["zarr_chunk_size"]),
        uint16_scale=float(st.session_state["uint16_scale"]),
        uint16_offset=float(st.session_state["uint16_offset"]),
        quantized_valid_max=base.quantized_valid_max,
        quantized_nodata=base.quantized_nodata,
    )


def main() -> None:
    st.set_page_config(page_title="Salinity Risk Config UI", layout="wide")
    st.title("Salinity Risk Config UI")
    st.caption("独立 UI 模块：只负责参数组织、预设、配置生成和命令预览。")

    preset_name = st.sidebar.selectbox("预设", list(PRESETS.keys()), index=0)
    base = _load_preset(preset_name)

    st.sidebar.markdown(
        "**推荐策略**\n"
        "- 全图: `numpy + numexpr + group_batch`\n"
        "- HDD: `shared_multi_group_batch + multiband_uint16_tif`\n"
        "- tile: `1024/2048`\n"
        "- 分位数: `sample + 0.5-99.5`"
    )

    defaults = asdict(base)
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    col_basic, col_perf, col_io = st.columns(3)
    with col_basic:
        st.subheader("基础参数")
        st.text_input("输入影像", key="input_path")
        st.text_input("公式配置", key="formula_config_path")
        st.text_input("输出目录", key="output_root")
        st.text_input("日志文件", key="log_path")
        st.text_input("运行名", key="run_name")
        st.text_input("配置输出路径", key="config_save_path")
        st.selectbox("执行组", ["all", "B1", "B2", "B3"], key="group_selection")
        st.selectbox("输入值模式", ["reflectance", "uint16"], key="input_value_mode")
    with col_perf:
        st.subheader("计算与统计")
        st.selectbox("计算后端", ["numpy", "cupy"], key="compute_backend")
        st.selectbox("CPU 公式引擎", ["numexpr", "auto", "numpy"], key="cpu_formula_engine")
        st.selectbox("Layer1 模式", ["per_index", "per_group", "group_batch", "shared_multi_group_batch"], key="layer1_execution_mode")
        st.selectbox("分位数方法", ["histogram", "sample"], key="percentile_method")
        st.number_input("下分位", min_value=0.0, max_value=50.0, step=0.5, key="clip_p_low")
        st.number_input("上分位", min_value=50.0, max_value=100.0, step=0.5, key="clip_p_high")
        st.number_input("Histogram bins", min_value=256, max_value=32768, step=256, key="percentile_bins")
        st.number_input("Percentile 样本数", min_value=10000, max_value=1000000, step=10000, key="percentile_sample_size")
        st.number_input("CRITIC 采样数", min_value=1000, max_value=500000, step=1000, key="sample_size")
        st.number_input("随机种子", min_value=0, max_value=999999, step=1, key="random_seed")
        st.number_input("日志间隔", min_value=1, max_value=10000, step=1, key="window_log_interval")
        st.number_input("GPU 设备号", min_value=0, max_value=7, step=1, key="gpu_device_id")
    with col_io:
        st.subheader("I/O 与缓存")
        st.selectbox("中间缓存", ["uint16_tif", "multiband_uint16_tif", "float32_tif", "zarr_uint16"], key="normalized_cache_backend")
        st.checkbox("额外输出 float32 归一化 TIF", key="export_float32_outputs")
        st.selectbox("处理块大小", [512, 1024, 2048], key="processing_tile_size")
        st.selectbox("输出压缩", ["DEFLATE", "LZW"], key="output_compress")
        st.selectbox("输出 Predictor", [3, 2, 1], key="output_predictor")
        st.selectbox("缓存压缩", ["DEFLATE", "LZW"], key="cache_compress")
        st.selectbox("缓存 Predictor", [2, 1, 3], key="cache_predictor")
        st.selectbox("输出块 X", [512, 1024, 2048], key="output_blockxsize")
        st.selectbox("输出块 Y", [512, 1024, 2048], key="output_blockysize")
        st.selectbox("缓存块 X", [512, 1024, 2048], key="cache_blockxsize")
        st.selectbox("缓存块 Y", [512, 1024, 2048], key="cache_blockysize")
        st.selectbox("Zarr Chunk", [256, 512, 1024, 2048], key="zarr_chunk_size")
        st.number_input("高无效率告警阈值", min_value=0.0, max_value=1.0, step=0.05, key="warning_invalid_ratio")
        st.number_input("uint16 scale", format="%.10f", key="uint16_scale")
        st.number_input("uint16 offset", format="%.10f", key="uint16_offset")

    current = _state_from_form(base)
    pipeline_config = build_pipeline_config(current)
    commands = build_cli_commands(current)

    action_col1, action_col2 = st.columns([1, 3])
    with action_col1:
        if st.button("保存配置", use_container_width=True):
            saved_path = save_pipeline_config(current)
            st.success(f"已保存：{saved_path}")
    with action_col2:
        st.info("这个 UI 不直接跑长任务，只负责生成配置和命令，保持解耦。")

    st.subheader("推荐命令")
    st.code("\n".join(commands), language="bash")

    st.subheader("配置 JSON")
    st.code(json.dumps(pipeline_config, ensure_ascii=False, indent=2), language="json")


if __name__ == "__main__":
    main()
