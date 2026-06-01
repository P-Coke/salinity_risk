from __future__ import annotations

import json
import logging
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from salinity_risk.config import PipelineConfig
from salinity_risk.core.backend import ArrayBackend, resolve_backend
from salinity_risk.core.formulas import FormulaEvaluator, FormulaSpec, load_formula_specs
from salinity_risk.core.progress import ProgressTracker
from salinity_risk.core.validators import assert_float32_arrays, assert_same_shape, validate_band_mapping
from salinity_risk.io.raster_io import (
    ensure_parent,
    iter_windows,
    read_alias_bands,
)
from salinity_risk.io.cache_io import (
    open_layer1_cache_writer,
)


@dataclass(slots=True)
class IndexSummary:
    abbreviation: str
    valid_count: int
    invalid_ratio: float
    p2: float
    p98: float
    norm_min: float
    norm_max: float
    raw_min: float = float("nan")
    raw_max: float = float("nan")
    bound_source: str = "percentile"


class StreamingHistogram:
    def __init__(self, bins: int) -> None:
        self.bins = bins
        self.hist = np.zeros(bins, dtype=np.int64)
        self.lower: float | None = None
        self.upper: float | None = None
        self.count = 0

    def update(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        finite = values[np.isfinite(values)].astype(np.float32, copy=False)
        if finite.size == 0:
            return
        chunk_min = float(np.min(finite))
        chunk_max = float(np.max(finite))
        if self.lower is None or self.upper is None:
            self.lower, self.upper = self._initial_range(chunk_min, chunk_max)
        elif chunk_min < self.lower or chunk_max > self.upper:
            self._expand_range(chunk_min, chunk_max)
        indices = self._to_indices(finite)
        self.hist += np.bincount(indices, minlength=self.bins)
        self.count += int(finite.size)

    def percentile(self, q: float) -> float:
        if self.count == 0 or self.lower is None or self.upper is None:
            return float("nan")
        cumulative = np.cumsum(self.hist)
        target = (q / 100.0) * max(self.count - 1, 0)
        idx = int(np.searchsorted(cumulative, target, side="left"))
        idx = min(max(idx, 0), self.bins - 1)
        bin_width = (self.upper - self.lower) / self.bins
        return float(self.lower + ((idx + 0.5) * bin_width))

    def _initial_range(self, lower: float, upper: float) -> tuple[float, float]:
        if np.isclose(lower, upper):
            delta = max(abs(lower) * 0.01, 1e-3)
            return lower - delta, upper + delta
        return lower, upper

    def _expand_range(self, chunk_min: float, chunk_max: float) -> None:
        assert self.lower is not None and self.upper is not None
        new_lower = min(self.lower, chunk_min)
        new_upper = max(self.upper, chunk_max)
        if np.isclose(new_lower, new_upper):
            new_upper = new_lower + 1e-3
        old_centers = self.lower + ((np.arange(self.bins, dtype=np.float32) + 0.5) / self.bins) * (
            self.upper - self.lower
        )
        rebinned = np.zeros_like(self.hist)
        indices = np.floor(((old_centers - new_lower) / (new_upper - new_lower)) * self.bins).astype(np.int32)
        indices = np.clip(indices, 0, self.bins - 1)
        np.add.at(rebinned, indices, self.hist)
        self.hist = rebinned
        self.lower = new_lower
        self.upper = new_upper

    def _to_indices(self, values: np.ndarray) -> np.ndarray:
        assert self.lower is not None and self.upper is not None
        scaled = np.floor(((values - self.lower) / (self.upper - self.lower)) * self.bins).astype(np.int32)
        return np.clip(scaled, 0, self.bins - 1)

    def to_state(self) -> dict[str, object]:
        return {
            "bins": self.bins,
            "hist": self.hist.tolist(),
            "lower": self.lower,
            "upper": self.upper,
            "count": self.count,
        }

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "StreamingHistogram":
        estimator = cls(int(state["bins"]))
        estimator.hist = np.asarray(state["hist"], dtype=np.int64)
        estimator.lower = state["lower"]
        estimator.upper = state["upper"]
        estimator.count = int(state["count"])
        return estimator


class StreamingSampleQuantiles:
    def __init__(
        self,
        sample_size: int,
        seed: int,
        key_dtype: str = "float64",
        mode: str = "topk",
    ) -> None:
        if key_dtype not in {"float32", "float64"}:
            raise ValueError(f"Unsupported sample key dtype: {key_dtype}")
        if mode not in {"topk", "legacy_duplicate"}:
            raise ValueError(f"Unsupported sample mode: {mode}")
        self.sample_size = sample_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.values = np.empty(sample_size, dtype=np.float32)
        self.key_dtype = np.float32 if key_dtype == "float32" else np.float64
        self.mode = mode
        self.keys = np.empty(sample_size, dtype=self.key_dtype)
        self.filled = 0
        self.count = 0

    def update(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        finite = values[np.isfinite(values)].astype(np.float32, copy=False)
        if finite.size == 0:
            return
        new_keys = self.rng.random(finite.size, dtype=self.key_dtype)
        if self.filled < self.sample_size:
            room = self.sample_size - self.filled
            if finite.size <= room:
                end = self.filled + finite.size
                self.values[self.filled:end] = finite
                self.keys[self.filled:end] = new_keys
                self.filled = end
                self.count += int(finite.size)
                return
            selected = np.argpartition(new_keys, -room)[-room:]
            end = self.filled + room
            self.values[self.filled:end] = finite[selected]
            self.keys[self.filled:end] = new_keys[selected]
            self.filled = end
            if self.mode == "topk":
                self.count += int(finite.size)
                return

        threshold = float(np.min(self.keys[:self.filled]))
        candidate_mask = new_keys > threshold
        if np.any(candidate_mask):
            candidate_values = finite[candidate_mask]
            candidate_keys = new_keys[candidate_mask]
            current_values = self.values[:self.filled]
            current_keys = self.keys[:self.filled]
            combined_values = np.concatenate((current_values, candidate_values))
            combined_keys = np.concatenate((current_keys, candidate_keys))
            selected = np.argpartition(combined_keys, -self.sample_size)[-self.sample_size:]
            self.values[:self.sample_size] = combined_values[selected]
            self.keys[:self.sample_size] = combined_keys[selected]
            self.filled = self.sample_size
        self.count += int(finite.size)

    def percentile(self, q: float) -> float:
        if self.filled == 0:
            return float("nan")
        return float(np.quantile(self.values[:self.filled], q / 100.0))

    def to_state(self) -> dict[str, object]:
        return {
            "kind": "sample",
            "sample_size": self.sample_size,
            "seed": self.seed,
            "key_dtype": "float32" if self.key_dtype == np.float32 else "float64",
            "mode": self.mode,
            "resumable": False,
        }


def _required_aliases(specs: tuple[FormulaSpec, ...]) -> list[str]:
    return sorted({alias for spec in specs for alias in spec.required_bands})


def _to_backend_bands(bands: dict[str, np.ndarray], backend: ArrayBackend):
    return {alias: backend.to_device(array) for alias, array in bands.items()}


def _normalize(values, lower: float, upper: float, eps: float, backend: ArrayBackend):
    if upper - lower <= eps:
        return backend.zeros_like(values)
    clipped = backend.clip(values, lower, upper)
    return backend.astype_float32((clipped - lower) / backend.xp.float32(upper - lower))


def _build_normalized_window(
    raw,
    valid,
    lower: float,
    upper: float,
    config: PipelineConfig,
    backend: ArrayBackend,
) -> tuple[np.ndarray, float | None, float | None]:
    output = np.full(raw.shape, config.nodata_output, dtype=np.float32)
    if not backend.bool_any(valid):
        return output, None, None
    norm = _normalize(raw[valid], lower, upper, config.eps, backend)
    norm_cpu = backend.to_cpu(norm)
    valid_cpu = backend.mask_to_cpu(valid)
    output[valid_cpu] = norm_cpu
    return output, float(np.min(norm_cpu)), float(np.max(norm_cpu))


def _report_path(config: PipelineConfig, group: str) -> Path:
    return config.layer1_report_dir() / f"{group}_index_stats.csv"


def _manifest_path(config: PipelineConfig, group: str) -> Path:
    return config.manifest_dir() / f"{group}_layer1_manifest.json"


def _checkpoint_path(config: PipelineConfig, group: str, abbr: str | None = None) -> Path:
    suffix = f"_{abbr}" if abbr else ""
    return config.manifest_dir() / f"{group}{suffix}_layer1_checkpoint.json"


def _load_checkpoint(config: PipelineConfig, group: str, abbr: str | None = None) -> dict[str, object] | None:
    checkpoint_path = _checkpoint_path(config, group, abbr)
    if not checkpoint_path.exists():
        return None
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if (
        payload.get("group") != group
        or payload.get("abbr") != abbr
        or payload.get("input_path") != str(config.input_path)
        or payload.get("run_name") != config.run_name
    ):
        return None
    return payload


def _save_checkpoint(config: PipelineConfig, group: str, payload: dict[str, object], abbr: str | None = None) -> None:
    checkpoint_path = _checkpoint_path(config, group, abbr)
    ensure_parent(checkpoint_path)
    checkpoint_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_manifest(config: PipelineConfig, group: str, rows: list[dict[str, object]]) -> None:
    manifest_path = _manifest_path(config, group)
    ensure_parent(manifest_path)
    manifest_path.write_text(
        json.dumps(
            {
                "group": group,
                "input_path": str(config.input_path),
                "formula_config_path": str(config.formula_config_path),
                "run_name": config.run_name,
                "layer1_execution_mode": config.layer1_execution_mode,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _summary_from_row(row: dict[str, object]) -> IndexSummary:
    return IndexSummary(
        abbreviation=str(row["abbreviation"]),
        valid_count=int(row["valid_count"]),
        invalid_ratio=float(row["invalid_ratio"]),
        p2=float(row["p2"]),
        p98=float(row["p98"]),
        norm_min=float(row["norm_min"]),
        norm_max=float(row["norm_max"]),
        raw_min=float(row["raw_min"]) if row.get("raw_min") not in (None, "") else float("nan"),
        raw_max=float(row["raw_max"]) if row.get("raw_max") not in (None, "") else float("nan"),
        bound_source=str(row.get("bound_source", "percentile")),
    )


def _load_report_rows(config: PipelineConfig, group: str) -> list[dict[str, object]]:
    report_path = _report_path(config, group)
    if not report_path.exists():
        return []
    return pd.read_csv(report_path).to_dict(orient="records")


def _write_report_and_manifest(config: PipelineConfig, group: str, rows: list[dict[str, object]]) -> None:
    report_path = _report_path(config, group)
    ensure_parent(report_path)
    pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")
    _write_manifest(config, group, rows)


def _make_percentile_estimator(config: PipelineConfig, seed_offset: int = 0):
    if config.percentile_method == "sample":
        return StreamingSampleQuantiles(
            config.percentile_sample_size,
            config.random_seed + seed_offset,
            config.percentile_sample_key_dtype,
            config.percentile_sample_mode,
        )
    return StreamingHistogram(config.percentile_bins)


def _restore_single_estimator(config: PipelineConfig, payload: dict[str, object] | None, seed_offset: int = 0):
    if config.percentile_method == "sample":
        return _make_percentile_estimator(config, seed_offset)
    if not payload or "estimator" not in payload:
        return _make_percentile_estimator(config, seed_offset)
    estimator_state = payload["estimator"]  # type: ignore[index]
    if isinstance(estimator_state, dict) and estimator_state.get("kind") == "sample":
        return _make_percentile_estimator(config, seed_offset)
    return StreamingHistogram.from_state(estimator_state)


def _restore_estimators(specs: tuple[FormulaSpec, ...], payload: dict[str, object] | None, config: PipelineConfig):
    estimators_payload = payload.get("estimators") if payload else None  # type: ignore[union-attr]
    restored = {}
    for index, spec in enumerate(specs):
        if config.percentile_method == "sample":
            restored[spec.abbr] = _make_percentile_estimator(config, index)
            continue
        if estimators_payload and spec.abbr in estimators_payload:  # type: ignore[operator]
            restored[spec.abbr] = StreamingHistogram.from_state(estimators_payload[spec.abbr])  # type: ignore[index]
        else:
            restored[spec.abbr] = _make_percentile_estimator(config, index)
    return restored


def _restore_float_map(specs: tuple[FormulaSpec, ...], payload: dict[str, object] | None, field_name: str, default: float):
    if not payload or field_name not in payload or payload[field_name] is None:
        return {spec.abbr: default for spec in specs}
    out: dict[str, float] = {}
    values = payload[field_name]  # type: ignore[index]
    for spec in specs:
        raw = values.get(spec.abbr)  # type: ignore[union-attr]
        out[spec.abbr] = default if raw is None else float(raw)
    return out


def _serialize_float_map(values: dict[str, float]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, value in values.items():
        out[key] = None if np.isnan(value) or np.isinf(value) else float(value)
    return out


def _build_bundle_checkpoint_payload(
    config: PipelineConfig,
    group: str,
    stage: str,
    total_windows: int,
    completed_windows: int,
    valid_counts: dict[str, int],
    estimators: dict[str, object],
    thresholds: dict[str, tuple[float, float]] | None,
    norm_mins: dict[str, float] | None,
    norm_maxs: dict[str, float] | None,
    raw_mins: dict[str, float] | None = None,
    raw_maxs: dict[str, float] | None = None,
) -> dict[str, object]:
    return {
        "group": group,
        "abbr": None,
        "input_path": str(config.input_path),
        "run_name": config.run_name,
        "stage": stage,
        "total_windows": total_windows,
        "completed_windows": completed_windows,
        "valid_counts": valid_counts,
        "estimators": {key: estimator.to_state() for key, estimator in estimators.items()},
        "thresholds": None if thresholds is None else {key: {"p2": value[0], "p98": value[1]} for key, value in thresholds.items()},
        "norm_mins": None if norm_mins is None else _serialize_float_map(norm_mins),
        "norm_maxs": None if norm_maxs is None else _serialize_float_map(norm_maxs),
        "raw_mins": None if raw_mins is None else _serialize_float_map(raw_mins),
        "raw_maxs": None if raw_maxs is None else _serialize_float_map(raw_maxs),
    }


def _build_single_checkpoint_payload(
    config: PipelineConfig,
    group: str,
    spec: FormulaSpec,
    stage: str,
    total_windows: int,
    completed_windows: int,
    valid_count: int,
    estimator: object,
    threshold: tuple[float, float] | None,
    norm_min: float | None,
    norm_max: float | None,
    raw_min: float | None = None,
    raw_max: float | None = None,
    bound_source: str | None = None,
) -> dict[str, object]:
    return {
        "group": group,
        "abbr": spec.abbr,
        "input_path": str(config.input_path),
        "run_name": config.run_name,
        "stage": stage,
        "total_windows": total_windows,
        "completed_windows": completed_windows,
        "valid_count": valid_count,
        "estimator": estimator.to_state(),
        "threshold": None if threshold is None else {"p2": threshold[0], "p98": threshold[1]},
        "norm_min": None if norm_min is None or np.isnan(norm_min) or np.isinf(norm_min) else float(norm_min),
        "norm_max": None if norm_max is None or np.isnan(norm_max) or np.isinf(norm_max) else float(norm_max),
        "raw_min": None if raw_min is None or np.isnan(raw_min) or np.isinf(raw_min) else float(raw_min),
        "raw_max": None if raw_max is None or np.isnan(raw_max) or np.isinf(raw_max) else float(raw_max),
        "bound_source": bound_source,
    }


def _load_group_completed_summaries(config: PipelineConfig, group: str) -> list[IndexSummary] | None:
    payload = _load_checkpoint(config, group)
    if not payload or payload.get("stage") != "completed":
        return None
    rows = _load_report_rows(config, group)
    if not rows:
        return None
    return [_summary_from_row(row) for row in rows]


def _build_summary_row(group: str, spec: FormulaSpec, summary: IndexSummary) -> dict[str, object]:
    return {
        "group": group,
        "index_name": spec.full_name,
        "abbreviation": spec.abbr,
        "expression": spec.expression,
        "required_bands": ",".join(spec.required_bands),
        "direction": spec.direction,
        **asdict(summary),
    }


def _stable_seed_offset(name: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(name))


def _update_running_minmax(values: np.ndarray, current_min: float, current_max: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return current_min, current_max
    return min(current_min, float(np.min(finite))), max(current_max, float(np.max(finite)))


def _resolve_normalization_bounds(
    config: PipelineConfig,
    raw_min: float,
    raw_max: float,
    percentile_lower: float,
    percentile_upper: float,
) -> tuple[float, float, str]:
    if np.isinf(raw_min) or np.isinf(raw_max):
        return percentile_lower, percentile_upper, "percentile"
    if raw_max - raw_min <= config.eps:
        return raw_min, raw_max, "raw_minmax"
    if not config.apply_clip_before_normalization:
        return raw_min, raw_max, "raw_minmax"
    if not np.isfinite(percentile_lower) or not np.isfinite(percentile_upper):
        if config.fallback_to_raw_minmax:
            return raw_min, raw_max, "raw_minmax_fallback"
        return percentile_lower, percentile_upper, "percentile"
    if percentile_upper - percentile_lower <= config.eps:
        if config.fallback_to_raw_minmax:
            return raw_min, raw_max, "raw_minmax_fallback"
        return percentile_lower, percentile_upper, "percentile"
    return percentile_lower, percentile_upper, "percentile"


def _compute_index_output(
    config: PipelineConfig,
    group: str,
    spec: FormulaSpec,
    evaluator: FormulaEvaluator,
    logger: logging.Logger,
    backend: ArrayBackend,
    aliases: list[str],
    alias_to_band: dict[str, int],
) -> IndexSummary:
    checkpoint = _load_checkpoint(config, group, spec.abbr)
    existing_rows = {str(row["abbreviation"]): row for row in _load_report_rows(config, group)}
    if checkpoint and checkpoint.get("stage") == "completed" and spec.abbr in existing_rows:
        logger.info("Layer1 %s %s already completed for run=%s. Reusing existing output.", group, spec.abbr, config.run_name)
        return _summary_from_row(existing_rows[spec.abbr])

    estimator = _restore_single_estimator(config, checkpoint, seed_offset=_stable_seed_offset(spec.abbr))
    valid_count = int(checkpoint.get("valid_count", 0)) if checkpoint else 0
    raw_min = float(checkpoint["raw_min"]) if checkpoint and checkpoint.get("raw_min") is not None else np.inf
    raw_max = float(checkpoint["raw_max"]) if checkpoint and checkpoint.get("raw_max") is not None else -np.inf
    output_dir = config.layer1_group_dir(group)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(config.input_path) as src:
        validate_band_mapping(config.band_mapping, src.count)
        total_pixels = src.width * src.height
        total_windows = sum(1 for _ in iter_windows(src, config.processing_tile_size))
        first_pass_progress = ProgressTracker(logger, f"Layer1 {group} {spec.abbr} first pass", total_windows, config.window_log_interval)
        second_pass_progress = ProgressTracker(logger, f"Layer1 {group} {spec.abbr} second pass", total_windows, config.window_log_interval)

        first_pass_completed = 0
        can_resume_first_pass = config.percentile_method == "histogram"
        if checkpoint and checkpoint.get("stage") == "first_pass" and can_resume_first_pass:
            first_pass_completed = int(checkpoint.get("completed_windows", 0))
            logger.info("Layer1 %s %s resuming first pass from window %s/%s", group, spec.abbr, first_pass_completed, total_windows)
        elif checkpoint and checkpoint.get("stage") in {"second_pass", "completed"}:
            first_pass_completed = total_windows
        elif checkpoint and checkpoint.get("stage") == "first_pass" and not can_resume_first_pass:
            logger.info(
                "Layer1 %s %s first pass checkpoint exists, but percentile_method=%s rebuilds the sample from scratch.",
                group,
                spec.abbr,
                config.percentile_method,
            )

        logger.info(
            "Layer1 %s %s running in per_index mode. First pass only builds p2/p98 stats; output tif appears in second pass.",
            group,
            spec.abbr,
        )

        for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
            if window_idx <= first_pass_completed:
                continue
            bands = read_alias_bands(src, alias_to_band, aliases, window, config)
            assert_same_shape(bands, f"{group} {spec.abbr} first pass")
            assert_float32_arrays(bands, f"{group} {spec.abbr} first pass")
            backend_bands = _to_backend_bands(bands, backend)
            local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
            raw, valid = evaluator.evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
            if backend.bool_any(valid):
                raw_cpu = backend.to_cpu(raw[valid])
                estimator.update(raw_cpu)
                raw_min, raw_max = _update_running_minmax(raw_cpu, raw_min, raw_max)
                valid_count += backend.count_nonzero(valid)
            first_pass_progress.update(window_idx)
            if window_idx % config.window_log_interval == 0 or window_idx == total_windows:
                _save_checkpoint(
                    config,
                    group,
                    _build_single_checkpoint_payload(
                        config,
                        group,
                        spec,
                        "first_pass",
                        total_windows,
                        window_idx,
                        valid_count,
                        estimator,
                        None,
                        None,
                        None,
                        raw_min,
                        raw_max,
                    ),
                    spec.abbr,
                )

        percentile_threshold = (
            estimator.percentile(config.clip_percentiles[0]),
            estimator.percentile(config.clip_percentiles[1]),
        )
        threshold = _resolve_normalization_bounds(config, raw_min, raw_max, percentile_threshold[0], percentile_threshold[1])
        second_pass_completed = 0
        norm_min = np.inf
        norm_max = -np.inf
        if checkpoint and checkpoint.get("stage") in {"second_pass", "completed"}:
            second_pass_completed = int(checkpoint.get("completed_windows", 0))
            logger.info("Layer1 %s %s resuming second pass from window %s/%s", group, spec.abbr, second_pass_completed, total_windows)
            saved_threshold = checkpoint.get("threshold")
            if saved_threshold:
                threshold = (float(saved_threshold["p2"]), float(saved_threshold["p98"]))  # type: ignore[index]
            raw_min = float(checkpoint["raw_min"]) if checkpoint.get("raw_min") is not None else raw_min
            raw_max = float(checkpoint["raw_max"]) if checkpoint.get("raw_max") is not None else raw_max
            bound_source = str(checkpoint.get("bound_source") or threshold[2])
            if checkpoint.get("norm_min") is not None:
                norm_min = float(checkpoint["norm_min"])
            if checkpoint.get("norm_max") is not None:
                norm_max = float(checkpoint["norm_max"])
        else:
            bound_source = threshold[2]
            _save_checkpoint(
                config,
                group,
                _build_single_checkpoint_payload(
                    config,
                    group,
                    spec,
                    "second_pass",
                    total_windows,
                    0,
                    valid_count,
                    estimator,
                    (threshold[0], threshold[1]),
                    np.inf,
                    -np.inf,
                    raw_min,
                    raw_max,
                    bound_source,
                ),
                spec.abbr,
            )

        output_path = output_dir / f"{spec.abbr}_norm.tif"
        with ExitStack() as stack:
            writer = open_layer1_cache_writer(config, group, (spec,), src, output_dir, stack)
            writer.prepare_index(spec.abbr, threshold[0], threshold[1], raw_min, raw_max, bound_source)
            for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
                if window_idx <= second_pass_completed:
                    continue
                bands = read_alias_bands(src, alias_to_band, aliases, window, config)
                assert_same_shape(bands, f"{group} {spec.abbr} second pass")
                assert_float32_arrays(bands, f"{group} {spec.abbr} second pass")
                backend_bands = _to_backend_bands(bands, backend)
                local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                raw, valid = evaluator.evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                normalized_window, window_norm_min, window_norm_max = _build_normalized_window(
                    raw,
                    valid,
                    threshold[0],
                    threshold[1],
                    config,
                    backend,
                )
                if window_norm_min is not None:
                    norm_min = min(norm_min, window_norm_min)
                    norm_max = max(norm_max, window_norm_max if window_norm_max is not None else window_norm_min)
                writer.write_window(spec.abbr, window, normalized_window)
                second_pass_progress.update(window_idx)
                if window_idx % config.window_log_interval == 0 or window_idx == total_windows:
                    _save_checkpoint(
                        config,
                        group,
                        _build_single_checkpoint_payload(
                            config,
                            group,
                            spec,
                            "second_pass",
                            total_windows,
                            window_idx,
                            valid_count,
                            estimator,
                            (threshold[0], threshold[1]),
                            norm_min,
                            norm_max,
                            raw_min,
                            raw_max,
                            bound_source,
                        ),
                        spec.abbr,
                    )

    invalid_ratio = 1.0 - (valid_count / total_pixels if total_pixels else 0.0)
    if invalid_ratio >= config.warning_invalid_ratio:
        logger.warning("%s invalid ratio is high: %.4f", spec.abbr, invalid_ratio)
    if valid_count > 0 and threshold[1] - threshold[0] <= config.eps:
        logger.warning("%s collapsed to a constant field after normalization bounds resolution.", spec.abbr)

    summary = IndexSummary(
        abbreviation=spec.abbr,
        valid_count=valid_count,
        invalid_ratio=invalid_ratio,
        p2=threshold[0],
        p98=threshold[1],
        norm_min=float("nan") if np.isinf(norm_min) else float(norm_min),
        norm_max=float("nan") if np.isinf(norm_max) else float(norm_max),
        raw_min=float("nan") if np.isinf(raw_min) else float(raw_min),
        raw_max=float("nan") if np.isinf(raw_max) else float(raw_max),
        bound_source=bound_source,
    )
    _save_checkpoint(
        config,
        group,
        _build_single_checkpoint_payload(
            config,
            group,
            spec,
            "completed",
            total_windows,
            total_windows,
            valid_count,
            estimator,
            (threshold[0], threshold[1]),
            summary.norm_min,
            summary.norm_max,
            summary.raw_min,
            summary.raw_max,
            summary.bound_source,
        ),
        spec.abbr,
    )
    logger.info(
        "Layer1 %s %s completed. Output=%s",
        group,
        spec.abbr,
        config.layer1_cache_path(group)
        if config.normalized_cache_backend == "zarr_uint16"
        else config.quantized_cache_path(group, spec.abbr)
        if config.normalized_cache_backend == "uint16_tif"
        else output_path,
    )
    return summary


def _compute_group_mode(
    config: PipelineConfig,
    group: str,
    logger: logging.Logger,
    backend: ArrayBackend,
    specs: tuple[FormulaSpec, ...],
    evaluators: dict[str, FormulaEvaluator],
    aliases: list[str],
    alias_to_band: dict[str, int],
) -> list[IndexSummary]:
    checkpoint = _load_checkpoint(config, group)
    mode_label = "group_batch" if config.layer1_execution_mode == "group_batch" else "per_group"
    if checkpoint and checkpoint.get("stage") == "completed":
        summaries = _load_group_completed_summaries(config, group)
        if summaries is not None:
            logger.info(
                "Layer1 %s already completed for run=%s in mode=%s. Reusing existing outputs.",
                group,
                config.run_name,
                mode_label,
            )
            return summaries

    estimators = _restore_estimators(specs, checkpoint, config)
    valid_counts = (
        {spec.abbr: int(checkpoint["valid_counts"][spec.abbr]) for spec in specs}  # type: ignore[index]
        if checkpoint and "valid_counts" in checkpoint
        else {spec.abbr: 0 for spec in specs}
    )
    raw_mins = _restore_float_map(specs, checkpoint, "raw_mins", np.inf)
    raw_maxs = _restore_float_map(specs, checkpoint, "raw_maxs", -np.inf)

    output_dir = config.layer1_group_dir(group)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.layer1_report_dir().mkdir(parents=True, exist_ok=True)
    logger.info(
        "Layer1 start for %s into %s with backend=%s mode=%s percentile_method=%s cpu_formula_engine=%s",
        group,
        output_dir,
        backend.name,
        mode_label,
        config.percentile_method,
        config.cpu_formula_engine,
    )

    with rasterio.open(config.input_path) as src:
        validate_band_mapping(config.band_mapping, src.count)
        total_pixels = src.width * src.height
        total_windows = sum(1 for _ in iter_windows(src, config.processing_tile_size))
        first_pass_progress = ProgressTracker(logger, f"Layer1 {group} first pass", total_windows, config.window_log_interval)
        second_pass_progress = ProgressTracker(logger, f"Layer1 {group} second pass", total_windows, config.window_log_interval)
        first_pass_completed_windows = 0
        can_resume_first_pass = config.percentile_method == "histogram"
        if checkpoint and checkpoint.get("stage") == "first_pass" and can_resume_first_pass:
            first_pass_completed_windows = int(checkpoint.get("completed_windows", 0))
            logger.info("Layer1 %s resuming first pass from window %s/%s", group, first_pass_completed_windows, total_windows)
        elif checkpoint and checkpoint.get("stage") in {"second_pass", "completed"}:
            first_pass_completed_windows = total_windows
        elif checkpoint and checkpoint.get("stage") == "first_pass" and not can_resume_first_pass:
            logger.info(
                "Layer1 %s first pass checkpoint exists, but percentile_method=%s rebuilds sample estimators from scratch.",
                group,
                config.percentile_method,
            )

        logger.info(
            "Layer1 %s %s first pass only builds p2/p98 stats. No tif output is created until second pass.",
            group,
            mode_label,
        )

        for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
            if window_idx <= first_pass_completed_windows:
                continue
            bands = read_alias_bands(src, alias_to_band, aliases, window, config)
            assert_same_shape(bands, f"{group} first pass")
            assert_float32_arrays(bands, f"{group} first pass")
            backend_bands = _to_backend_bands(bands, backend)
            for spec in specs:
                local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                raw, valid = evaluators[spec.abbr].evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                if backend.bool_any(valid):
                    raw_cpu = backend.to_cpu(raw[valid])
                    estimators[spec.abbr].update(raw_cpu)
                    raw_mins[spec.abbr], raw_maxs[spec.abbr] = _update_running_minmax(
                        raw_cpu,
                        raw_mins[spec.abbr],
                        raw_maxs[spec.abbr],
                    )
                    valid_counts[spec.abbr] += backend.count_nonzero(valid)
            first_pass_progress.update(window_idx)
            if window_idx % config.window_log_interval == 0 or window_idx == total_windows:
                _save_checkpoint(
                    config,
                    group,
                    _build_bundle_checkpoint_payload(
                        config,
                        group,
                        "first_pass",
                        total_windows,
                        window_idx,
                        valid_counts,
                        estimators,
                        None,
                        None,
                        None,
                        raw_mins,
                        raw_maxs,
                    ),
                )

        thresholds: dict[str, tuple[float, float]] = {}
        bound_sources: dict[str, str] = {}
        for spec in specs:
            percentile_lower = estimators[spec.abbr].percentile(config.clip_percentiles[0])
            percentile_upper = estimators[spec.abbr].percentile(config.clip_percentiles[1])
            lower, upper, bound_source = _resolve_normalization_bounds(
                config,
                raw_mins[spec.abbr],
                raw_maxs[spec.abbr],
                percentile_lower,
                percentile_upper,
            )
            thresholds[spec.abbr] = (lower, upper)
            bound_sources[spec.abbr] = bound_source
        _save_checkpoint(
            config,
            group,
            _build_bundle_checkpoint_payload(
                config,
                group,
                "second_pass",
                total_windows,
                0,
                valid_counts,
                estimators,
                thresholds,
                {spec.abbr: np.inf for spec in specs},
                {spec.abbr: -np.inf for spec in specs},
                raw_mins,
                raw_maxs,
            ),
        )

        second_pass_completed_windows = 0
        if checkpoint and checkpoint.get("stage") in {"second_pass", "completed"}:
            second_pass_completed_windows = int(checkpoint.get("completed_windows", 0))
            logger.info("Layer1 %s resuming second pass from window %s/%s", group, second_pass_completed_windows, total_windows)
            saved_thresholds = checkpoint.get("thresholds")
            if saved_thresholds:
                thresholds = {
                    spec.abbr: (
                        float(saved_thresholds[spec.abbr]["p2"]),  # type: ignore[index]
                        float(saved_thresholds[spec.abbr]["p98"]),  # type: ignore[index]
                    )
                    for spec in specs
                }
            bound_sources = {spec.abbr: "checkpoint" for spec in specs}
        else:
            bound_sources = bound_sources

        norm_mins = _restore_float_map(
            specs,
            checkpoint if checkpoint and checkpoint.get("stage") in {"second_pass", "completed"} else None,
            "norm_mins",
            np.inf,
        )
        norm_maxs = _restore_float_map(
            specs,
            checkpoint if checkpoint and checkpoint.get("stage") in {"second_pass", "completed"} else None,
            "norm_maxs",
            -np.inf,
        )

        with ExitStack() as stack:
            writer = open_layer1_cache_writer(config, group, specs, src, output_dir, stack)
            for spec in specs:
                writer.prepare_index(
                    spec.abbr,
                    thresholds[spec.abbr][0],
                    thresholds[spec.abbr][1],
                    raw_mins[spec.abbr],
                    raw_maxs[spec.abbr],
                    bound_sources[spec.abbr],
                )
            for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
                if window_idx <= second_pass_completed_windows:
                    continue
                bands = read_alias_bands(src, alias_to_band, aliases, window, config)
                assert_same_shape(bands, f"{group} second pass")
                assert_float32_arrays(bands, f"{group} second pass")
                backend_bands = _to_backend_bands(bands, backend)
                for spec in specs:
                    local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                    raw, valid = evaluators[spec.abbr].evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                    lower, upper = thresholds[spec.abbr]
                    normalized_window, window_norm_min, window_norm_max = _build_normalized_window(
                        raw,
                        valid,
                        lower,
                        upper,
                        config,
                        backend,
                    )
                    if window_norm_min is not None:
                        norm_mins[spec.abbr] = min(norm_mins[spec.abbr], window_norm_min)
                        norm_maxs[spec.abbr] = max(norm_maxs[spec.abbr], window_norm_max if window_norm_max is not None else window_norm_min)
                    writer.write_window(spec.abbr, window, normalized_window)
                second_pass_progress.update(window_idx)
                if window_idx % config.window_log_interval == 0 or window_idx == total_windows:
                    _save_checkpoint(
                        config,
                        group,
                        _build_bundle_checkpoint_payload(
                            config,
                            group,
                            "second_pass",
                            total_windows,
                            window_idx,
                            valid_counts,
                            estimators,
                            thresholds,
                            norm_mins,
                            norm_maxs,
                            raw_mins,
                            raw_maxs,
                        ),
                    )

    rows: list[dict[str, object]] = []
    summaries: list[IndexSummary] = []
    for spec in specs:
        valid_count = valid_counts[spec.abbr]
        invalid_ratio = 1.0 - (valid_count / total_pixels if total_pixels else 0.0)
        if invalid_ratio >= config.warning_invalid_ratio:
            logger.warning("%s invalid ratio is high: %.4f", spec.abbr, invalid_ratio)
        lower, upper = thresholds[spec.abbr]
        norm_min = float("nan") if np.isinf(norm_mins[spec.abbr]) else float(norm_mins[spec.abbr])
        norm_max = float("nan") if np.isinf(norm_maxs[spec.abbr]) else float(norm_maxs[spec.abbr])
        if valid_count > 0 and upper - lower <= config.eps:
            logger.warning("%s collapsed to a constant field after normalization bounds resolution.", spec.abbr)
        summary = IndexSummary(
            spec.abbr,
            valid_count,
            invalid_ratio,
            lower,
            upper,
            norm_min,
            norm_max,
            float("nan") if np.isinf(raw_mins[spec.abbr]) else float(raw_mins[spec.abbr]),
            float("nan") if np.isinf(raw_maxs[spec.abbr]) else float(raw_maxs[spec.abbr]),
            bound_sources[spec.abbr],
        )
        summaries.append(summary)
        rows.append(_build_summary_row(group, spec, summary))

    _write_report_and_manifest(config, group, rows)
    _save_checkpoint(
        config,
        group,
        _build_bundle_checkpoint_payload(
            config,
            group,
            "completed",
            total_windows,
            total_windows,
            valid_counts,
            estimators,
            thresholds,
            norm_mins,
            norm_maxs,
        ),
    )
    logger.info("Layer1 completed for %s in mode=%s. Report=%s", group, mode_label, _report_path(config, group))
    return summaries


def _compute_per_index_mode(
    config: PipelineConfig,
    group: str,
    logger: logging.Logger,
    backend: ArrayBackend,
    specs: tuple[FormulaSpec, ...],
    evaluators: dict[str, FormulaEvaluator],
    aliases: list[str],
    alias_to_band: dict[str, int],
) -> list[IndexSummary]:
    report_rows_by_abbr = {str(row["abbreviation"]): row for row in _load_report_rows(config, group)}
    summaries: list[IndexSummary] = []
    logger.info(
        "Layer1 start for %s with backend=%s mode=per_index percentile_method=%s cpu_formula_engine=%s",
        group,
        backend.name,
        config.percentile_method,
        config.cpu_formula_engine,
    )

    for spec in specs:
        summary = _compute_index_output(
            config=config,
            group=group,
            spec=spec,
            evaluator=evaluators[spec.abbr],
            logger=logger,
            backend=backend,
            aliases=aliases,
            alias_to_band=alias_to_band,
        )
        summaries.append(summary)
        report_rows_by_abbr[spec.abbr] = _build_summary_row(group, spec, summary)
        ordered_rows = [report_rows_by_abbr[current.abbr] for current in specs if current.abbr in report_rows_by_abbr]
        _write_report_and_manifest(config, group, ordered_rows)

    _save_checkpoint(
        config,
        group,
        {
            "group": group,
            "abbr": None,
            "input_path": str(config.input_path),
            "run_name": config.run_name,
            "stage": "completed",
            "mode": "per_index",
            "completed_indices": [spec.abbr for spec in specs],
        },
    )
    logger.info("Layer1 completed for %s in per_index mode. Report=%s", group, _report_path(config, group))
    return summaries


def _group_runtime_context(
    config: PipelineConfig,
    group: str,
    formula_groups: dict[str, tuple[FormulaSpec, ...]],
) -> dict[str, object]:
    specs = formula_groups[group]
    return {
        "group": group,
        "specs": specs,
        "evaluators": {spec.abbr: FormulaEvaluator(spec.expression) for spec in specs},
        "valid_counts": {spec.abbr: 0 for spec in specs},
        "estimators": {spec.abbr: _make_percentile_estimator(config, _stable_seed_offset(f"{group}:{spec.abbr}")) for spec in specs},
        "raw_mins": {spec.abbr: np.inf for spec in specs},
        "raw_maxs": {spec.abbr: -np.inf for spec in specs},
        "norm_mins": {spec.abbr: np.inf for spec in specs},
        "norm_maxs": {spec.abbr: -np.inf for spec in specs},
        "thresholds": {},
        "bound_sources": {},
    }


def _finalize_group_rows(
    config: PipelineConfig,
    group: str,
    specs: tuple[FormulaSpec, ...],
    valid_counts: dict[str, int],
    thresholds: dict[str, tuple[float, float]],
    norm_mins: dict[str, float],
    norm_maxs: dict[str, float],
    raw_mins: dict[str, float],
    raw_maxs: dict[str, float],
    bound_sources: dict[str, str],
    total_pixels: int,
    logger: logging.Logger,
) -> list[IndexSummary]:
    rows: list[dict[str, object]] = []
    summaries: list[IndexSummary] = []
    for spec in specs:
        valid_count = valid_counts[spec.abbr]
        invalid_ratio = 1.0 - (valid_count / total_pixels if total_pixels else 0.0)
        if invalid_ratio >= config.warning_invalid_ratio:
            logger.warning("%s invalid ratio is high: %.4f", spec.abbr, invalid_ratio)
        lower, upper = thresholds[spec.abbr]
        norm_min = float("nan") if np.isinf(norm_mins[spec.abbr]) else float(norm_mins[spec.abbr])
        norm_max = float("nan") if np.isinf(norm_maxs[spec.abbr]) else float(norm_maxs[spec.abbr])
        if valid_count > 0 and upper - lower <= config.eps:
            logger.warning("%s collapsed to a constant field after normalization bounds resolution.", spec.abbr)
        summary = IndexSummary(
            spec.abbr,
            valid_count,
            invalid_ratio,
            lower,
            upper,
            norm_min,
            norm_max,
            float("nan") if np.isinf(raw_mins[spec.abbr]) else float(raw_mins[spec.abbr]),
            float("nan") if np.isinf(raw_maxs[spec.abbr]) else float(raw_maxs[spec.abbr]),
            bound_sources[spec.abbr],
        )
        summaries.append(summary)
        rows.append(_build_summary_row(group, spec, summary))
    _write_report_and_manifest(config, group, rows)
    return summaries


def compute_groups_indices_shared(
    config: PipelineConfig,
    groups: tuple[str, ...],
    logger: logging.Logger,
) -> dict[str, list[IndexSummary]]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    formula_groups = load_formula_specs(config.formula_config_path)
    contexts = {group: _group_runtime_context(config, group, formula_groups) for group in groups}
    aliases = sorted({alias for group in groups for spec in formula_groups[group] for alias in spec.required_bands})
    alias_to_band = config.alias_to_band_index()

    logger.info(
        "Layer1 shared_multi_group_batch start for groups=%s backend=%s percentile_method=%s cpu_formula_engine=%s",
        ",".join(groups),
        backend.name,
        config.percentile_method,
        config.cpu_formula_engine,
    )

    with rasterio.open(config.input_path) as src:
        validate_band_mapping(config.band_mapping, src.count)
        total_pixels = src.width * src.height
        total_windows = sum(1 for _ in iter_windows(src, config.processing_tile_size))
        first_pass_progress = ProgressTracker(logger, "Layer1 shared first pass", total_windows, config.window_log_interval)
        second_pass_progress = ProgressTracker(logger, "Layer1 shared second pass", total_windows, config.window_log_interval)

        for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
            bands = read_alias_bands(src, alias_to_band, aliases, window, config)
            assert_same_shape(bands, "shared first pass")
            assert_float32_arrays(bands, "shared first pass")
            backend_bands = _to_backend_bands(bands, backend)
            for group in groups:
                specs = contexts[group]["specs"]  # type: ignore[index]
                evaluators = contexts[group]["evaluators"]  # type: ignore[index]
                valid_counts = contexts[group]["valid_counts"]  # type: ignore[index]
                estimators = contexts[group]["estimators"]  # type: ignore[index]
                raw_mins = contexts[group]["raw_mins"]  # type: ignore[index]
                raw_maxs = contexts[group]["raw_maxs"]  # type: ignore[index]
                for spec in specs:
                    local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                    raw, valid = evaluators[spec.abbr].evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                    if backend.bool_any(valid):
                        raw_cpu = backend.to_cpu(raw[valid])
                        estimators[spec.abbr].update(raw_cpu)
                        raw_mins[spec.abbr], raw_maxs[spec.abbr] = _update_running_minmax(raw_cpu, raw_mins[spec.abbr], raw_maxs[spec.abbr])
                        valid_counts[spec.abbr] += backend.count_nonzero(valid)
            first_pass_progress.update(window_idx)

        with ExitStack() as stack:
            writers = {}
            for group in groups:
                specs = contexts[group]["specs"]  # type: ignore[index]
                raw_mins = contexts[group]["raw_mins"]  # type: ignore[index]
                raw_maxs = contexts[group]["raw_maxs"]  # type: ignore[index]
                estimators = contexts[group]["estimators"]  # type: ignore[index]
                thresholds = contexts[group]["thresholds"]  # type: ignore[index]
                bound_sources = contexts[group]["bound_sources"]  # type: ignore[index]
                output_dir = config.layer1_group_dir(group)
                output_dir.mkdir(parents=True, exist_ok=True)
                writer = open_layer1_cache_writer(config, group, specs, src, output_dir, stack)
                for spec in specs:
                    percentile_lower = estimators[spec.abbr].percentile(config.clip_percentiles[0])
                    percentile_upper = estimators[spec.abbr].percentile(config.clip_percentiles[1])
                    lower, upper, bound_source = _resolve_normalization_bounds(
                        config,
                        raw_mins[spec.abbr],
                        raw_maxs[spec.abbr],
                        percentile_lower,
                        percentile_upper,
                    )
                    thresholds[spec.abbr] = (lower, upper)
                    bound_sources[spec.abbr] = bound_source
                    writer.prepare_index(spec.abbr, lower, upper, raw_mins[spec.abbr], raw_maxs[spec.abbr], bound_source)
                writers[group] = writer

            for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
                bands = read_alias_bands(src, alias_to_band, aliases, window, config)
                assert_same_shape(bands, "shared second pass")
                assert_float32_arrays(bands, "shared second pass")
                backend_bands = _to_backend_bands(bands, backend)
                for group in groups:
                    specs = contexts[group]["specs"]  # type: ignore[index]
                    evaluators = contexts[group]["evaluators"]  # type: ignore[index]
                    thresholds = contexts[group]["thresholds"]  # type: ignore[index]
                    norm_mins = contexts[group]["norm_mins"]  # type: ignore[index]
                    norm_maxs = contexts[group]["norm_maxs"]  # type: ignore[index]
                    for spec in specs:
                        local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                        raw, valid = evaluators[spec.abbr].evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                        lower, upper = thresholds[spec.abbr]
                        normalized_window, window_norm_min, window_norm_max = _build_normalized_window(raw, valid, lower, upper, config, backend)
                        if window_norm_min is not None:
                            norm_mins[spec.abbr] = min(norm_mins[spec.abbr], window_norm_min)
                            norm_maxs[spec.abbr] = max(norm_maxs[spec.abbr], window_norm_max if window_norm_max is not None else window_norm_min)
                        writers[group].write_window(spec.abbr, window, normalized_window)
                second_pass_progress.update(window_idx)

    out: dict[str, list[IndexSummary]] = {}
    for group in groups:
        specs = contexts[group]["specs"]  # type: ignore[index]
        summaries = _finalize_group_rows(
            config,
            group,
            specs,
            contexts[group]["valid_counts"],  # type: ignore[index]
            contexts[group]["thresholds"],  # type: ignore[index]
            contexts[group]["norm_mins"],  # type: ignore[index]
            contexts[group]["norm_maxs"],  # type: ignore[index]
            contexts[group]["raw_mins"],  # type: ignore[index]
            contexts[group]["raw_maxs"],  # type: ignore[index]
            contexts[group]["bound_sources"],  # type: ignore[index]
            total_pixels,
            logger,
        )
        out[group] = summaries
    return out


def compute_group_indices(config: PipelineConfig, group: str, logger: logging.Logger) -> list[IndexSummary]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    formula_groups = load_formula_specs(config.formula_config_path)
    specs = formula_groups[group]
    evaluators = {spec.abbr: FormulaEvaluator(spec.expression) for spec in specs}
    aliases = _required_aliases(specs)
    alias_to_band = config.alias_to_band_index()

    if config.layer1_execution_mode == "per_index":
        return _compute_per_index_mode(config, group, logger, backend, specs, evaluators, aliases, alias_to_band)
    if config.layer1_execution_mode in {"per_group", "group_batch", "shared_multi_group_batch"}:
        return _compute_group_mode(config, group, logger, backend, specs, evaluators, aliases, alias_to_band)
    raise ValueError(f"Unsupported layer1_execution_mode: {config.layer1_execution_mode}")


def first_pass_only_group_indices(config: PipelineConfig, group: str, logger: logging.Logger) -> list[IndexSummary]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    formula_groups = load_formula_specs(config.formula_config_path)
    specs = formula_groups[group]
    evaluators = {spec.abbr: FormulaEvaluator(spec.expression) for spec in specs}
    aliases = _required_aliases(specs)
    alias_to_band = config.alias_to_band_index()

    if config.layer1_execution_mode == "per_index":
        raise ValueError("first-pass-only is intended for group-style modes, not per_index.")

    if config.layer1_execution_mode == "shared_multi_group_batch":
        raise ValueError("first-pass-only group mode does not support shared_multi_group_batch.")

    return _compute_first_pass_only_group_mode(config, group, logger, backend, specs, evaluators, aliases, alias_to_band)


def _compute_first_pass_only_group_mode(
    config: PipelineConfig,
    group: str,
    logger: logging.Logger,
    backend: ArrayBackend,
    specs: tuple[FormulaSpec, ...],
    evaluators: dict[str, FormulaEvaluator],
    aliases: list[str],
    alias_to_band: dict[str, int],
) -> list[IndexSummary]:
    checkpoint = _load_checkpoint(config, group)
    report_rows_by_abbr = {str(row["abbreviation"]): row for row in _load_report_rows(config, group)}
    if checkpoint and checkpoint.get("stage") == "first_pass" and checkpoint.get("valid_counts"):
        logger.info("Layer1 %s first-pass-only resuming from checkpoint.", group)

    estimators = _restore_estimators(specs, checkpoint, config)
    valid_counts = (
        {spec.abbr: int(checkpoint["valid_counts"][spec.abbr]) for spec in specs}  # type: ignore[index]
        if checkpoint and "valid_counts" in checkpoint
        else {spec.abbr: 0 for spec in specs}
    )
    raw_mins = _restore_float_map(specs, checkpoint, "raw_mins", np.inf)
    raw_maxs = _restore_float_map(specs, checkpoint, "raw_maxs", -np.inf)

    output_dir = config.layer1_group_dir(group)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.layer1_report_dir().mkdir(parents=True, exist_ok=True)
    logger.info(
        "Layer1 start for %s into %s with backend=%s mode=first_pass_only percentile_method=%s cpu_formula_engine=%s",
        group,
        output_dir,
        backend.name,
        config.layer1_execution_mode,
        config.percentile_method,
        config.cpu_formula_engine,
    )

    with rasterio.open(config.input_path) as src:
        validate_band_mapping(config.band_mapping, src.count)
        total_pixels = src.width * src.height
        total_windows = sum(1 for _ in iter_windows(src, config.processing_tile_size))
        first_pass_progress = ProgressTracker(logger, f"Layer1 {group} first pass", total_windows, config.window_log_interval)
        first_pass_completed_windows = 0
        can_resume_first_pass = config.percentile_method == "histogram"
        if checkpoint and checkpoint.get("stage") == "first_pass" and can_resume_first_pass:
            first_pass_completed_windows = int(checkpoint.get("completed_windows", 0))
            logger.info("Layer1 %s resuming first pass from window %s/%s", group, first_pass_completed_windows, total_windows)

        logger.info("Layer1 %s first-pass-only mode: computing thresholds only, no second pass output will be written.", group)

        for window_idx, (_, window) in enumerate(iter_windows(src, config.processing_tile_size), start=1):
            if window_idx <= first_pass_completed_windows:
                continue
            bands = read_alias_bands(src, alias_to_band, aliases, window, config)
            assert_same_shape(bands, f"{group} first pass")
            assert_float32_arrays(bands, f"{group} first pass")
            backend_bands = _to_backend_bands(bands, backend)
            for spec in specs:
                local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                raw, valid = evaluators[spec.abbr].evaluate(local_bands, config.eps, backend, config.cpu_formula_engine)
                if backend.bool_any(valid):
                    raw_cpu = backend.to_cpu(raw[valid])
                    estimators[spec.abbr].update(raw_cpu)
                    raw_mins[spec.abbr], raw_maxs[spec.abbr] = _update_running_minmax(raw_cpu, raw_mins[spec.abbr], raw_maxs[spec.abbr])
                    valid_counts[spec.abbr] += backend.count_nonzero(valid)
            first_pass_progress.update(window_idx)
            if window_idx % config.window_log_interval == 0 or window_idx == total_windows:
                _save_checkpoint(
                    config,
                    group,
                    _build_bundle_checkpoint_payload(
                        config,
                        group,
                        "first_pass",
                        total_windows,
                        window_idx,
                        valid_counts,
                        estimators,
                        None,
                        None,
                        None,
                        raw_mins,
                        raw_maxs,
                    ),
                )

    thresholds: dict[str, tuple[float, float]] = {}
    bound_sources: dict[str, str] = {}
    for spec in specs:
        percentile_lower = estimators[spec.abbr].percentile(config.clip_percentiles[0])
        percentile_upper = estimators[spec.abbr].percentile(config.clip_percentiles[1])
        lower, upper, bound_source = _resolve_normalization_bounds(
            config,
            raw_mins[spec.abbr],
            raw_maxs[spec.abbr],
            percentile_lower,
            percentile_upper,
        )
        thresholds[spec.abbr] = (lower, upper)
        bound_sources[spec.abbr] = bound_source

    _write_report_and_manifest(
        config,
        group,
        [
            _build_summary_row(
                group,
                spec,
                IndexSummary(
                    abbreviation=spec.abbr,
                    valid_count=valid_counts[spec.abbr],
                    invalid_ratio=1.0 - (valid_counts[spec.abbr] / total_pixels if total_pixels else 0.0),
                    p2=thresholds[spec.abbr][0],
                    p98=thresholds[spec.abbr][1],
                    norm_min=float("nan"),
                    norm_max=float("nan"),
                    raw_min=float("nan") if np.isinf(raw_mins[spec.abbr]) else float(raw_mins[spec.abbr]),
                    raw_max=float("nan") if np.isinf(raw_maxs[spec.abbr]) else float(raw_maxs[spec.abbr]),
                    bound_source=bound_sources[spec.abbr],
                ),
            )
            for spec in specs
        ],
    )

    summaries = [
        IndexSummary(
            abbreviation=spec.abbr,
            valid_count=valid_counts[spec.abbr],
            invalid_ratio=1.0 - (valid_counts[spec.abbr] / total_pixels if total_pixels else 0.0),
            p2=thresholds[spec.abbr][0],
            p98=thresholds[spec.abbr][1],
            norm_min=float("nan"),
            norm_max=float("nan"),
            raw_min=float("nan") if np.isinf(raw_mins[spec.abbr]) else float(raw_mins[spec.abbr]),
            raw_max=float("nan") if np.isinf(raw_maxs[spec.abbr]) else float(raw_maxs[spec.abbr]),
            bound_source=bound_sources[spec.abbr],
        )
        for spec in specs
    ]

    _save_checkpoint(
        config,
        group,
        _build_bundle_checkpoint_payload(
            config,
            group,
            "completed",
            total_windows,
            total_windows,
            valid_counts,
            estimators,
            thresholds,
            {spec.abbr: float("nan") for spec in specs},
            {spec.abbr: float("nan") for spec in specs},
            raw_mins,
            raw_maxs,
        ),
    )
    logger.info("Layer1 first-pass-only completed for %s. Report=%s", group, _report_path(config, group))
    return summaries


def _write_collection_layer1_manifest(config: PipelineConfig, group: str, payload: dict[str, object]) -> None:
    path = config.manifest_dir() / f"{group}_layer1_collection_manifest.json"
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_collection_threshold_report(
    config: PipelineConfig,
    group: str,
    specs: tuple[FormulaSpec, ...],
    thresholds: dict[str, tuple[float, float]],
    valid_counts: dict[str, int],
    total_pixels: int,
    raw_mins: dict[str, float],
    raw_maxs: dict[str, float],
    bound_sources: dict[str, str],
) -> None:
    path = config.layer1_report_dir() / f"{group}_global_thresholds.csv"
    ensure_parent(path)
    rows = []
    for spec in specs:
        lower, upper = thresholds[spec.abbr]
        valid_count = valid_counts[spec.abbr]
        rows.append(
            {
                "group": group,
                "index_name": spec.full_name,
                "abbreviation": spec.abbr,
                "expression": spec.expression,
                "required_bands": ",".join(spec.required_bands),
                "global_valid_count": valid_count,
                "global_invalid_ratio": 1.0 - (valid_count / total_pixels if total_pixels else 0.0),
                "p_low": lower,
                "p_high": upper,
                "raw_min": raw_mins[spec.abbr],
                "raw_max": raw_maxs[spec.abbr],
                "bound_source": bound_sources[spec.abbr],
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _apply_global_thresholds_to_tile(
    tile_config: PipelineConfig,
    group: str,
    logger: logging.Logger,
    backend: ArrayBackend,
    specs: tuple[FormulaSpec, ...],
    evaluators: dict[str, FormulaEvaluator],
    aliases: list[str],
    alias_to_band: dict[str, int],
    thresholds: dict[str, tuple[float, float]],
    raw_mins: dict[str, float],
    raw_maxs: dict[str, float],
    bound_sources: dict[str, str],
) -> list[IndexSummary]:
    output_dir = tile_config.layer1_group_dir(group)
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_config.layer1_report_dir().mkdir(parents=True, exist_ok=True)

    with rasterio.open(tile_config.input_path) as src:
        validate_band_mapping(tile_config.band_mapping, src.count)
        total_pixels = src.width * src.height
        total_windows = sum(1 for _ in iter_windows(src, tile_config.processing_tile_size))
        progress = ProgressTracker(
            logger,
            f"Layer1 {group} {tile_config.input_stem} global second pass",
            total_windows,
            tile_config.window_log_interval,
        )
        valid_counts = {spec.abbr: 0 for spec in specs}
        norm_mins = {spec.abbr: np.inf for spec in specs}
        norm_maxs = {spec.abbr: -np.inf for spec in specs}

        with ExitStack() as stack:
            writer = open_layer1_cache_writer(tile_config, group, specs, src, output_dir, stack)
            for spec in specs:
                writer.prepare_index(
                    spec.abbr,
                    thresholds[spec.abbr][0],
                    thresholds[spec.abbr][1],
                    raw_mins[spec.abbr],
                    raw_maxs[spec.abbr],
                    bound_sources[spec.abbr],
                )
            for window_idx, (_, window) in enumerate(iter_windows(src, tile_config.processing_tile_size), start=1):
                bands = read_alias_bands(src, alias_to_band, aliases, window, tile_config)
                assert_same_shape(bands, f"{group} second pass")
                assert_float32_arrays(bands, f"{group} second pass")
                backend_bands = _to_backend_bands(bands, backend)
                for spec in specs:
                    local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                    raw, valid = evaluators[spec.abbr].evaluate(local_bands, tile_config.eps, backend, tile_config.cpu_formula_engine)
                    lower, upper = thresholds[spec.abbr]
                    normalized_window, window_norm_min, window_norm_max = _build_normalized_window(
                        raw,
                        valid,
                        lower,
                        upper,
                        tile_config,
                        backend,
                    )
                    if backend.bool_any(valid):
                        valid_counts[spec.abbr] += backend.count_nonzero(valid)
                    if window_norm_min is not None:
                        norm_mins[spec.abbr] = min(norm_mins[spec.abbr], window_norm_min)
                        norm_maxs[spec.abbr] = max(norm_maxs[spec.abbr], window_norm_max if window_norm_max is not None else window_norm_min)
                    writer.write_window(spec.abbr, window, normalized_window)
                progress.update(window_idx)

    rows: list[dict[str, object]] = []
    summaries: list[IndexSummary] = []
    for spec in specs:
        valid_count = valid_counts[spec.abbr]
        invalid_ratio = 1.0 - (valid_count / total_pixels if total_pixels else 0.0)
        if invalid_ratio >= tile_config.warning_invalid_ratio:
            logger.warning("%s invalid ratio is high on tile %s: %.4f", spec.abbr, tile_config.input_stem, invalid_ratio)
        lower, upper = thresholds[spec.abbr]
        norm_min = float("nan") if np.isinf(norm_mins[spec.abbr]) else float(norm_mins[spec.abbr])
        norm_max = float("nan") if np.isinf(norm_maxs[spec.abbr]) else float(norm_maxs[spec.abbr])
        summary = IndexSummary(
            spec.abbr,
            valid_count,
            invalid_ratio,
            lower,
            upper,
            norm_min,
            norm_max,
            float("nan") if np.isinf(raw_mins[spec.abbr]) else float(raw_mins[spec.abbr]),
            float("nan") if np.isinf(raw_maxs[spec.abbr]) else float(raw_maxs[spec.abbr]),
            bound_sources[spec.abbr],
        )
        summaries.append(summary)
        rows.append(_build_summary_row(group, spec, summary))
    _write_report_and_manifest(tile_config, group, rows)
    return summaries


def compute_group_indices_collection(
    config: PipelineConfig,
    group: str,
    input_paths: tuple[Path, ...],
    logger: logging.Logger,
) -> list[IndexSummary]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    formula_groups = load_formula_specs(config.formula_config_path)
    specs = formula_groups[group]
    evaluators = {spec.abbr: FormulaEvaluator(spec.expression) for spec in specs}
    aliases = _required_aliases(specs)
    alias_to_band = config.alias_to_band_index()
    estimators = {spec.abbr: _make_percentile_estimator(config, _stable_seed_offset(spec.abbr)) for spec in specs}
    valid_counts = {spec.abbr: 0 for spec in specs}
    raw_mins = {spec.abbr: np.inf for spec in specs}
    raw_maxs = {spec.abbr: -np.inf for spec in specs}
    total_pixels = 0

    logger.info(
        "Layer1 global-consistent collection start for %s with %s tiles backend=%s mode=%s percentile_method=%s",
        group,
        len(input_paths),
        backend.name,
        config.layer1_execution_mode,
        config.percentile_method,
    )

    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        with rasterio.open(tile_config.input_path) as src:
            validate_band_mapping(tile_config.band_mapping, src.count)
            total_pixels += src.width * src.height
            total_windows = sum(1 for _ in iter_windows(src, tile_config.processing_tile_size))
            progress = ProgressTracker(
                logger,
                f"Layer1 {group} {tile_config.input_stem} global first pass",
                total_windows,
                tile_config.window_log_interval,
            )
            for window_idx, (_, window) in enumerate(iter_windows(src, tile_config.processing_tile_size), start=1):
                bands = read_alias_bands(src, alias_to_band, aliases, window, tile_config)
                assert_same_shape(bands, f"{group} collection first pass")
                assert_float32_arrays(bands, f"{group} collection first pass")
                backend_bands = _to_backend_bands(bands, backend)
                for spec in specs:
                    local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                    raw, valid = evaluators[spec.abbr].evaluate(local_bands, tile_config.eps, backend, tile_config.cpu_formula_engine)
                    if backend.bool_any(valid):
                        raw_cpu = backend.to_cpu(raw[valid])
                        estimators[spec.abbr].update(raw_cpu)
                        raw_mins[spec.abbr], raw_maxs[spec.abbr] = _update_running_minmax(
                            raw_cpu,
                            raw_mins[spec.abbr],
                            raw_maxs[spec.abbr],
                        )
                        valid_counts[spec.abbr] += backend.count_nonzero(valid)
                progress.update(window_idx)

    thresholds: dict[str, tuple[float, float]] = {}
    bound_sources: dict[str, str] = {}
    for spec in specs:
        percentile_lower = estimators[spec.abbr].percentile(config.clip_percentiles[0])
        percentile_upper = estimators[spec.abbr].percentile(config.clip_percentiles[1])
        lower, upper, bound_source = _resolve_normalization_bounds(
            config,
            raw_mins[spec.abbr],
            raw_maxs[spec.abbr],
            percentile_lower,
            percentile_upper,
        )
        thresholds[spec.abbr] = (lower, upper)
        bound_sources[spec.abbr] = bound_source
    _write_collection_threshold_report(config, group, specs, thresholds, valid_counts, total_pixels, raw_mins, raw_maxs, bound_sources)

    collection_rows: list[dict[str, object]] = []
    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        summaries = _apply_global_thresholds_to_tile(
            tile_config,
            group,
            logger,
            backend,
            specs,
            evaluators,
            aliases,
            alias_to_band,
            thresholds,
            raw_mins,
            raw_maxs,
            bound_sources,
        )
        collection_rows.append(
            {
                "tile": tile_config.input_stem,
                "input_path": str(tile_path),
                "rows": [_build_summary_row(group, spec, summary) for spec, summary in zip(specs, summaries)],
            }
        )

    _write_collection_layer1_manifest(
        config,
        group,
        {
            "group": group,
            "mode": "global_collection",
            "layer1_execution_mode": config.layer1_execution_mode,
            "input_paths": [str(path) for path in input_paths],
            "clip_percentiles": list(config.clip_percentiles),
            "thresholds": {abbr: {"p_low": values[0], "p_high": values[1]} for abbr, values in thresholds.items()},
            "raw_bounds": {
                abbr: {"raw_min": raw_mins[abbr], "raw_max": raw_maxs[abbr], "bound_source": bound_sources[abbr]}
                for abbr in thresholds
            },
            "tiles": collection_rows,
        },
    )

    return [
        IndexSummary(
            abbreviation=spec.abbr,
            valid_count=valid_counts[spec.abbr],
            invalid_ratio=1.0 - (valid_counts[spec.abbr] / total_pixels if total_pixels else 0.0),
            p2=thresholds[spec.abbr][0],
            p98=thresholds[spec.abbr][1],
            norm_min=float("nan"),
            norm_max=float("nan"),
        )
        for spec in specs
    ]


def compute_groups_indices_collection_shared(
    config: PipelineConfig,
    groups: tuple[str, ...],
    input_paths: tuple[Path, ...],
    logger: logging.Logger,
) -> dict[str, list[IndexSummary]]:
    backend = resolve_backend(config.compute_backend, config.gpu_device_id)
    formula_groups = load_formula_specs(config.formula_config_path)
    contexts = {group: _group_runtime_context(config, group, formula_groups) for group in groups}
    aliases = sorted({alias for group in groups for spec in formula_groups[group] for alias in spec.required_bands})
    alias_to_band = config.alias_to_band_index()
    total_pixels = 0

    logger.info(
        "Layer1 shared global-consistent collection start for groups=%s with %s tiles backend=%s percentile_method=%s",
        ",".join(groups),
        len(input_paths),
        backend.name,
        config.percentile_method,
    )

    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        with rasterio.open(tile_config.input_path) as src:
            validate_band_mapping(tile_config.band_mapping, src.count)
            total_pixels += src.width * src.height
            total_windows = sum(1 for _ in iter_windows(src, tile_config.processing_tile_size))
            progress = ProgressTracker(
                logger,
                f"Layer1 shared {tile_config.input_stem} global first pass",
                total_windows,
                tile_config.window_log_interval,
            )
            for window_idx, (_, window) in enumerate(iter_windows(src, tile_config.processing_tile_size), start=1):
                bands = read_alias_bands(src, alias_to_band, aliases, window, tile_config)
                assert_same_shape(bands, "shared collection first pass")
                assert_float32_arrays(bands, "shared collection first pass")
                backend_bands = _to_backend_bands(bands, backend)
                for group in groups:
                    specs = contexts[group]["specs"]  # type: ignore[index]
                    evaluators = contexts[group]["evaluators"]  # type: ignore[index]
                    valid_counts = contexts[group]["valid_counts"]  # type: ignore[index]
                    estimators = contexts[group]["estimators"]  # type: ignore[index]
                    raw_mins = contexts[group]["raw_mins"]  # type: ignore[index]
                    raw_maxs = contexts[group]["raw_maxs"]  # type: ignore[index]
                    for spec in specs:
                        local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                        raw, valid = evaluators[spec.abbr].evaluate(local_bands, tile_config.eps, backend, tile_config.cpu_formula_engine)
                        if backend.bool_any(valid):
                            raw_cpu = backend.to_cpu(raw[valid])
                            estimators[spec.abbr].update(raw_cpu)
                            raw_mins[spec.abbr], raw_maxs[spec.abbr] = _update_running_minmax(raw_cpu, raw_mins[spec.abbr], raw_maxs[spec.abbr])
                            valid_counts[spec.abbr] += backend.count_nonzero(valid)
                progress.update(window_idx)

    for group in groups:
        specs = contexts[group]["specs"]  # type: ignore[index]
        thresholds = contexts[group]["thresholds"]  # type: ignore[index]
        bound_sources = contexts[group]["bound_sources"]  # type: ignore[index]
        raw_mins = contexts[group]["raw_mins"]  # type: ignore[index]
        raw_maxs = contexts[group]["raw_maxs"]  # type: ignore[index]
        estimators = contexts[group]["estimators"]  # type: ignore[index]
        for spec in specs:
            percentile_lower = estimators[spec.abbr].percentile(config.clip_percentiles[0])
            percentile_upper = estimators[spec.abbr].percentile(config.clip_percentiles[1])
            lower, upper, bound_source = _resolve_normalization_bounds(
                config,
                raw_mins[spec.abbr],
                raw_maxs[spec.abbr],
                percentile_lower,
                percentile_upper,
            )
            thresholds[spec.abbr] = (lower, upper)
            bound_sources[spec.abbr] = bound_source
        _write_collection_threshold_report(
            config,
            group,
            specs,
            thresholds,
            contexts[group]["valid_counts"],  # type: ignore[index]
            total_pixels,
            raw_mins,
            raw_maxs,
            bound_sources,
        )

    collection_rows = {group: [] for group in groups}
    for tile_path in input_paths:
        tile_config = config.with_input_path(tile_path)
        tile_alias_to_band = tile_config.alias_to_band_index()
        with rasterio.open(tile_config.input_path) as src:
            validate_band_mapping(tile_config.band_mapping, src.count)
            tile_total_pixels = src.width * src.height
            total_windows = sum(1 for _ in iter_windows(src, tile_config.processing_tile_size))
            progress = ProgressTracker(
                logger,
                f"Layer1 shared {tile_config.input_stem} global second pass",
                total_windows,
                tile_config.window_log_interval,
            )
            tile_contexts = {
                group: {
                    "valid_counts": {spec.abbr: 0 for spec in contexts[group]["specs"]},  # type: ignore[index]
                    "norm_mins": {spec.abbr: np.inf for spec in contexts[group]["specs"]},  # type: ignore[index]
                    "norm_maxs": {spec.abbr: -np.inf for spec in contexts[group]["specs"]},  # type: ignore[index]
                }
                for group in groups
            }
            with ExitStack() as stack:
                writers = {}
                for group in groups:
                    specs = contexts[group]["specs"]  # type: ignore[index]
                    output_dir = tile_config.layer1_group_dir(group)
                    output_dir.mkdir(parents=True, exist_ok=True)
                    writer = open_layer1_cache_writer(tile_config, group, specs, src, output_dir, stack)
                    for spec in specs:
                        writer.prepare_index(
                            spec.abbr,
                            contexts[group]["thresholds"][spec.abbr][0],  # type: ignore[index]
                            contexts[group]["thresholds"][spec.abbr][1],  # type: ignore[index]
                            contexts[group]["raw_mins"][spec.abbr],  # type: ignore[index]
                            contexts[group]["raw_maxs"][spec.abbr],  # type: ignore[index]
                            contexts[group]["bound_sources"][spec.abbr],  # type: ignore[index]
                        )
                    writers[group] = writer

                for window_idx, (_, window) in enumerate(iter_windows(src, tile_config.processing_tile_size), start=1):
                    bands = read_alias_bands(src, tile_alias_to_band, aliases, window, tile_config)
                    assert_same_shape(bands, "shared collection second pass")
                    assert_float32_arrays(bands, "shared collection second pass")
                    backend_bands = _to_backend_bands(bands, backend)
                    for group in groups:
                        specs = contexts[group]["specs"]  # type: ignore[index]
                        evaluators = contexts[group]["evaluators"]  # type: ignore[index]
                        thresholds = contexts[group]["thresholds"]  # type: ignore[index]
                        tile_valid_counts = tile_contexts[group]["valid_counts"]
                        tile_norm_mins = tile_contexts[group]["norm_mins"]
                        tile_norm_maxs = tile_contexts[group]["norm_maxs"]
                        for spec in specs:
                            local_bands = {alias: backend_bands[alias] for alias in spec.required_bands}
                            raw, valid = evaluators[spec.abbr].evaluate(local_bands, tile_config.eps, backend, tile_config.cpu_formula_engine)
                            lower, upper = thresholds[spec.abbr]
                            normalized_window, window_norm_min, window_norm_max = _build_normalized_window(raw, valid, lower, upper, tile_config, backend)
                            if backend.bool_any(valid):
                                tile_valid_counts[spec.abbr] += backend.count_nonzero(valid)
                            if window_norm_min is not None:
                                tile_norm_mins[spec.abbr] = min(tile_norm_mins[spec.abbr], window_norm_min)
                                tile_norm_maxs[spec.abbr] = max(tile_norm_maxs[spec.abbr], window_norm_max if window_norm_max is not None else window_norm_min)
                            writers[group].write_window(spec.abbr, window, normalized_window)
                    progress.update(window_idx)

        for group in groups:
            specs = contexts[group]["specs"]  # type: ignore[index]
            summaries = _finalize_group_rows(
                tile_config,
                group,
                specs,
                tile_contexts[group]["valid_counts"],
                contexts[group]["thresholds"],  # type: ignore[index]
                tile_contexts[group]["norm_mins"],
                tile_contexts[group]["norm_maxs"],
                contexts[group]["raw_mins"],  # type: ignore[index]
                contexts[group]["raw_maxs"],  # type: ignore[index]
                contexts[group]["bound_sources"],  # type: ignore[index]
                tile_total_pixels,
                logger,
            )
            collection_rows[group].append(
                {
                    "tile": tile_config.input_stem,
                    "input_path": str(tile_path),
                    "rows": [_build_summary_row(group, spec, summary) for spec, summary in zip(specs, summaries)],
                }
            )

    for group in groups:
        _write_collection_layer1_manifest(
            config,
            group,
            {
                "group": group,
                "mode": "global_collection",
                "layer1_execution_mode": config.layer1_execution_mode,
                "input_paths": [str(path) for path in input_paths],
                "clip_percentiles": list(config.clip_percentiles),
                "thresholds": {
                    abbr: {"p_low": values[0], "p_high": values[1]}
                    for abbr, values in contexts[group]["thresholds"].items()  # type: ignore[index]
                },
                "raw_bounds": {
                    abbr: {
                        "raw_min": contexts[group]["raw_mins"][abbr],  # type: ignore[index]
                        "raw_max": contexts[group]["raw_maxs"][abbr],  # type: ignore[index]
                        "bound_source": contexts[group]["bound_sources"][abbr],  # type: ignore[index]
                    }
                    for abbr in contexts[group]["thresholds"]  # type: ignore[index]
                },
                "tiles": collection_rows[group],
            },
        )

    return {group: [_summary_from_row(row) for tile in collection_rows[group] for row in tile["rows"]] for group in groups}
