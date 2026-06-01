from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import zipfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import DatasetReader
from rasterio.warp import reproject
from rasterio.windows import Window

from salinity_risk.config import PipelineConfig
from salinity_risk.io.raster_io import build_output_profile, ensure_parent, iter_windows, open_output_dataset


RI_BY_N = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


DEFAULT_L3_FACTORS = (
    ("B1", "CSI", "综合盐分指数"),
    ("B2", "CSOIL", "综合土壤指数"),
    ("B3", "CVEG", "综合植被指数"),
    ("B4", "CGEO", "综合地理指数"),
)


class AhpSourceKind(str, Enum):
    WEIGHTS = "weights"
    MATRIX = "matrix"

@dataclass(frozen=True, slots=True)
class L3Factor:
    group: str
    name: str
    raster_path: Path
    direction: str = "positive"


@dataclass(frozen=True, slots=True)
class AhpEntropyPlan:
    factors: tuple[L3Factor, ...]
    ahp_matrix: tuple[tuple[float, ...], ...]
    sample_size: int = 100_000
    random_seed: int = 42


def validate_l3_plan(plan: AhpEntropyPlan) -> None:
    factor_count = len(plan.factors)
    if factor_count == 0:
        raise ValueError("L3 requires at least one factor raster.")
    if plan.ahp_matrix and len(plan.ahp_matrix) != factor_count:
        raise ValueError("AHP matrix row count must match factor count.")
    for row in plan.ahp_matrix:
        if len(row) != factor_count:
            raise ValueError("AHP matrix must be square and match factor count.")


@dataclass(frozen=True, slots=True)
class AhpResult:
    weights: np.ndarray
    lambda_max: float | None
    consistency_index: float | None
    consistency_ratio: float | None
    source_kind: AhpSourceKind


@dataclass(frozen=True, slots=True)
class L3SynthesisResult:
    output_path: Path
    report_json_path: Path
    report_csv_path: Path
    valid_pixel_count: int
    raw_min: float
    raw_max: float
    ahp_weights: np.ndarray
    entropy_weights: np.ndarray
    combined_weights: np.ndarray
    ahp_result: AhpResult


def compute_ahp_from_matrix(matrix: Iterable[Iterable[float]], *, cr_threshold: float = 0.1) -> AhpResult:
    values = np.asarray(tuple(tuple(row) for row in matrix), dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"AHP matrix must be square, got shape {values.shape}.")
    if values.shape[0] == 0:
        raise ValueError("AHP matrix must not be empty.")
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("AHP matrix must contain finite positive values.")

    eigenvalues, eigenvectors = np.linalg.eig(values)
    max_index = int(np.argmax(eigenvalues.real))
    lambda_max = float(eigenvalues[max_index].real)
    weights = np.abs(eigenvectors[:, max_index].real)
    weights = _normalize_weights(weights)

    n = values.shape[0]
    if n <= 2:
        ci = 0.0
        cr = 0.0
    else:
        ci = (lambda_max - n) / (n - 1)
        ri = RI_BY_N.get(n)
        if ri is None:
            raise ValueError(f"No RI value is configured for AHP matrix size {n}.")
        cr = ci / ri if ri else 0.0
    if cr > cr_threshold:
        raise ValueError(f"AHP consistency ratio CR={cr:.6f} exceeds threshold {cr_threshold}.")
    return AhpResult(weights=weights, lambda_max=lambda_max, consistency_index=float(ci), consistency_ratio=float(cr), source_kind=AhpSourceKind.MATRIX)


def ahp_weights_from_values(values: Iterable[float]) -> AhpResult:
    weights = np.asarray(tuple(values), dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("AHP weights must be a non-empty 1D sequence.")
    if np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError("AHP weights must contain finite non-negative values.")
    return AhpResult(weights=_normalize_weights(weights), lambda_max=None, consistency_index=None, consistency_ratio=None, source_kind=AhpSourceKind.WEIGHTS)


def load_ahp_weights_xlsx(path: Path, factors: tuple[L3Factor, ...]) -> AhpResult:
    rows = _read_first_sheet_rows(path)
    if not rows:
        raise ValueError(f"No rows found in AHP workbook: {path}")

    header = [str(value).strip() for value in rows[0]]
    name_idx = _find_header_index(header, ("指标名称", "名称", "index", "name"))
    weight_idx = _find_header_index(header, ("AHP权重", "权重", "weight", "ahp"))
    if name_idx is None or weight_idx is None:
        raise ValueError(f"AHP workbook must contain name and weight columns. Header={header}")

    weights_by_name: dict[str, float] = {}
    for row in rows[1:]:
        if len(row) <= max(name_idx, weight_idx):
            continue
        name = str(row[name_idx]).strip()
        if not name:
            continue
        weights_by_name[_canonical_name(name)] = float(row[weight_idx])

    factor_weights = []
    missing = []
    for factor in factors:
        aliases = {_canonical_name(factor.name), _canonical_name(factor.group)}
        if factor.group == "B1":
            aliases |= {_canonical_name("综合盐分指数"), _canonical_name("CSI")}
        elif factor.group == "B2":
            aliases |= {_canonical_name("综合土壤指数"), _canonical_name("CSOIL")}
        elif factor.group == "B3":
            aliases |= {_canonical_name("综合植被指数"), _canonical_name("CVEG")}
        elif factor.group == "B4":
            aliases |= {_canonical_name("综合地理指数"), _canonical_name("CGEO")}
        match = next((weights_by_name[key] for key in aliases if key in weights_by_name), None)
        if match is None:
            missing.append(f"{factor.group}:{factor.name}")
        else:
            factor_weights.append(match)
    if missing:
        raise ValueError(f"AHP workbook is missing factor weights: {missing}")
    return ahp_weights_from_values(factor_weights)


def build_default_l3_factors(output_root: Path, year: str) -> tuple[L3Factor, ...]:
    return tuple(
        L3Factor(group=group, name=name, raster_path=output_root / year / group / f"{abbr}_norm_{year}.tif")
        for group, abbr, name in DEFAULT_L3_FACTORS
    )


def prepare_aligned_l3_factors(
    factors: tuple[L3Factor, ...],
    *,
    cache_dir: Path,
    config: PipelineConfig,
    logger: logging.Logger | None = None,
    resampling: Resampling = Resampling.bilinear,
    overwrite: bool = False,
) -> tuple[L3Factor, ...]:
    logger = logger or logging.getLogger(__name__)
    if not factors:
        raise ValueError("No L3 factors supplied.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[L3Factor] = []
    with rasterio.open(factors[0].raster_path) as reference:
        profile = build_output_profile(reference, config)
        for factor in factors:
            with rasterio.open(factor.raster_path) as dataset:
                if _is_aligned(dataset, reference):
                    prepared.append(factor)
                    continue
                cache_path = cache_dir / f"{factor.group}_{factor.raster_path.stem}_aligned_to_{factors[0].group}.tif"
                if cache_path.exists() and not overwrite:
                    logger.info("L3 alignment cache exists: %s", cache_path)
                    prepared.append(L3Factor(factor.group, factor.name, cache_path, factor.direction))
                    continue
                logger.info("L3 alignment cache build: %s -> %s", factor.raster_path, cache_path)
                ensure_parent(cache_path)
                with open_output_dataset(cache_path, profile) as writer:
                    reproject(
                        source=rasterio.band(dataset, 1),
                        destination=rasterio.band(writer, 1),
                        src_transform=dataset.transform,
                        src_crs=dataset.crs,
                        src_nodata=dataset.nodata,
                        dst_transform=reference.transform,
                        dst_crs=reference.crs,
                        dst_nodata=config.nodata_output,
                        resampling=resampling,
                        num_threads=_gdal_thread_count(config.gdal_num_threads),
                    )
                prepared.append(L3Factor(factor.group, factor.name, cache_path, factor.direction))
    return tuple(prepared)


def synthesize_l3_ahp_entropy(
    plan: AhpEntropyPlan,
    *,
    output_path: Path,
    report_dir: Path,
    ahp_weights: AhpResult | None = None,
    config: PipelineConfig | None = None,
    logger: logging.Logger | None = None,
    resampling: Resampling = Resampling.bilinear,
    overwrite: bool = False,
) -> L3SynthesisResult:
    validate_l3_plan(plan)
    logger = logger or logging.getLogger(__name__)
    cfg = config or PipelineConfig(input_path=plan.factors[0].raster_path, formula_config_path=Path("config/formulas.json"))

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output_path}")
    missing = [str(factor.raster_path) for factor in plan.factors if not factor.raster_path.exists()]
    if missing:
        raise FileNotFoundError("Missing L3 factor rasters:\n" + "\n".join(missing))

    ahp_result = ahp_weights if ahp_weights is not None else compute_ahp_from_matrix(plan.ahp_matrix)
    if ahp_result.weights.size != len(plan.factors):
        raise ValueError("AHP weight count must match factor count.")

    with _open_factor_stack(plan.factors) as stack:
        reference = stack.reference
        total_windows = sum(1 for _ in iter_windows(reference, cfg.processing_tile_size))
        logger.info("L3 entropy pass 1/3 start: windows=%s reference=%s", total_windows, reference.name)
        sum_values = np.zeros(len(plan.factors), dtype=np.float64)
        sum_value_logs = np.zeros(len(plan.factors), dtype=np.float64)
        valid_pixel_count = 0
        for idx, (_, window) in enumerate(iter_windows(reference, cfg.processing_tile_size), start=1):
            values, valid = stack.read_window(window, resampling=resampling)
            if np.any(valid):
                valid_values = values[:, valid]
                sum_values += valid_values.sum(axis=1, dtype=np.float64)
                positive = valid_values > 0
                value_logs = np.zeros_like(valid_values, dtype=np.float32)
                np.log(valid_values, out=value_logs, where=positive)
                value_logs *= valid_values
                value_logs[~positive] = 0.0
                sum_value_logs += value_logs.sum(axis=1, dtype=np.float64)
                valid_pixel_count += int(valid_values.shape[1])
            _log_progress(logger, "L3 entropy sum", idx, total_windows, cfg.window_log_interval)

        if valid_pixel_count == 0:
            raise ValueError("No shared valid pixels found for L3 synthesis.")
        if np.any(sum_values <= cfg.eps):
            logger.warning("One or more L3 factors have near-zero valid sum; entropy fallback will be used where needed. sums=%s", sum_values.tolist())

        entropy_accumulator = np.zeros(len(plan.factors), dtype=np.float64)
        positive_sum = sum_values > cfg.eps
        entropy_accumulator[positive_sum] = (sum_value_logs[positive_sum] / sum_values[positive_sum]) - np.log(sum_values[positive_sum])
        entropy_values = -entropy_accumulator / math.log(valid_pixel_count) if valid_pixel_count > 1 else np.ones(len(plan.factors), dtype=np.float64)
        entropy_weights = _entropy_to_weights(entropy_values)
        combined_weights = _normalize_weights(ahp_result.weights * entropy_weights)

        logger.info("L3 raw min/max pass 2/3 start: combined_weights=%s", combined_weights.tolist())
        raw_min = np.inf
        raw_max = -np.inf
        for idx, (_, window) in enumerate(iter_windows(reference, cfg.processing_tile_size), start=1):
            values, valid = stack.read_window(window, resampling=resampling)
            if np.any(valid):
                weighted = np.tensordot(combined_weights.astype(np.float32), values[:, valid], axes=(0, 0))
                raw_min = min(raw_min, float(np.min(weighted)))
                raw_max = max(raw_max, float(np.max(weighted)))
            _log_progress(logger, "L3 raw minmax", idx, total_windows, cfg.window_log_interval)

        profile = build_output_profile(reference, cfg)
        logger.info("L3 write pass 3/3 start: output=%s raw_min=%s raw_max=%s", output_path, raw_min, raw_max)
        norm_min = np.inf
        norm_max = -np.inf
        with open_output_dataset(output_path, profile) as writer:
            for idx, (_, window) in enumerate(iter_windows(reference, cfg.processing_tile_size), start=1):
                values, valid = stack.read_window(window, resampling=resampling)
                output = np.full(valid.shape, cfg.nodata_output, dtype=np.float32)
                if np.any(valid):
                    weighted = np.tensordot(combined_weights.astype(np.float32), values[:, valid], axes=(0, 0))
                    if raw_max - raw_min <= cfg.eps:
                        normalized = np.zeros_like(weighted, dtype=np.float32)
                    else:
                        normalized = ((weighted - raw_min) / (raw_max - raw_min)).astype(np.float32, copy=False)
                    output[valid] = normalized
                    norm_min = min(norm_min, float(np.min(normalized)))
                    norm_max = max(norm_max, float(np.max(normalized)))
                writer.write(output, 1, window=window)
                _log_progress(logger, "L3 write", idx, total_windows, cfg.window_log_interval)

    report_dir.mkdir(parents=True, exist_ok=True)
    stem = output_path.stem
    report_json_path = report_dir / f"{stem}_l3_report.json"
    report_csv_path = report_dir / f"{stem}_l3_weights.csv"
    rows = [
        {
            "group": factor.group,
            "name": factor.name,
            "raster_path": str(factor.raster_path),
            "ahp_weight": float(ahp_result.weights[idx]),
            "entropy_value": float(entropy_values[idx]),
            "entropy_weight": float(entropy_weights[idx]),
            "combined_weight": float(combined_weights[idx]),
        }
        for idx, factor in enumerate(plan.factors)
    ]
    payload = {
        "output_path": str(output_path),
        "valid_pixel_count": valid_pixel_count,
        "raw_min": None if np.isinf(raw_min) else float(raw_min),
        "raw_max": None if np.isinf(raw_max) else float(raw_max),
        "norm_min": None if np.isinf(norm_min) else float(norm_min),
        "norm_max": None if np.isinf(norm_max) else float(norm_max),
        "ahp": {
            "source_kind": ahp_result.source_kind.value,
            "lambda_max": ahp_result.lambda_max,
            "consistency_index": ahp_result.consistency_index,
            "consistency_ratio": ahp_result.consistency_ratio,
        },
        "weights": rows,
    }
    ensure_parent(report_json_path)
    report_json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with report_csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return L3SynthesisResult(
        output_path=output_path,
        report_json_path=report_json_path,
        report_csv_path=report_csv_path,
        valid_pixel_count=valid_pixel_count,
        raw_min=float(raw_min),
        raw_max=float(raw_max),
        ahp_weights=ahp_result.weights,
        entropy_weights=entropy_weights,
        combined_weights=combined_weights,
        ahp_result=ahp_result,
    )


class _FactorStack:
    def __init__(self, datasets: tuple[DatasetReader, ...]) -> None:
        self.datasets = datasets
        self.reference = datasets[0]

    def read_window(self, window: Window, *, resampling: Resampling) -> tuple[np.ndarray, np.ndarray]:
        arrays = []
        ref = self.reference
        for dataset in self.datasets:
            if _is_aligned(dataset, ref):
                array = dataset.read(1, window=window).astype(np.float32, copy=False)
                array = _nodata_to_nan(array, dataset.nodata)
            else:
                array = np.full((int(window.height), int(window.width)), np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(dataset, 1),
                    destination=array,
                    src_transform=dataset.transform,
                    src_crs=dataset.crs,
                    src_nodata=dataset.nodata,
                    dst_transform=ref.window_transform(window),
                    dst_crs=ref.crs,
                    dst_nodata=np.nan,
                    resampling=resampling,
                )
                array = _nodata_to_nan(array, dataset.nodata)
            arrays.append(array)
        stack = np.stack(arrays, axis=0).astype(np.float32, copy=False)
        valid = np.all(np.isfinite(stack), axis=0)
        valid &= np.all(stack >= 0, axis=0)
        return stack, valid


class _open_factor_stack:
    def __init__(self, factors: tuple[L3Factor, ...]) -> None:
        self.factors = factors
        self.datasets: list[DatasetReader] = []

    def __enter__(self) -> _FactorStack:
        self.datasets = [rasterio.open(factor.raster_path) for factor in self.factors]
        return _FactorStack(tuple(self.datasets))

    def __exit__(self, *_exc) -> None:
        for dataset in self.datasets:
            dataset.close()


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    total = float(np.sum(weights))
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Weights must sum to a positive finite value.")
    return (weights / total).astype(np.float64, copy=False)


def _gdal_thread_count(value: str | None) -> int:
    if value is None:
        return 1
    if str(value).upper() == "ALL_CPUS":
        return os.cpu_count() or 1
    try:
        return max(1, int(value))
    except ValueError:
        return 1


def _entropy_to_weights(entropy_values: np.ndarray) -> np.ndarray:
    entropy_values = np.clip(np.nan_to_num(entropy_values, nan=1.0, posinf=1.0, neginf=1.0), 0.0, 1.0)
    diversity = 1.0 - entropy_values
    if float(np.sum(diversity)) <= 0:
        return np.full(entropy_values.shape[0], 1.0 / entropy_values.shape[0], dtype=np.float64)
    return _normalize_weights(diversity)


def _nodata_to_nan(array: np.ndarray, nodata: float | None) -> np.ndarray:
    out = array.astype(np.float32, copy=True)
    invalid = ~np.isfinite(out)
    if nodata is not None and np.isfinite(nodata):
        invalid |= out == np.float32(nodata)
    elif nodata is not None:
        invalid |= out <= np.float32(-3.0e38)
    out[invalid] = np.nan
    return out


def _is_aligned(dataset: DatasetReader, reference: DatasetReader) -> bool:
    return (
        dataset.width == reference.width
        and dataset.height == reference.height
        and str(dataset.crs) == str(reference.crs)
        and np.allclose(tuple(dataset.transform)[:6], tuple(reference.transform)[:6], rtol=0.0, atol=1e-8)
    )


def _log_progress(logger: logging.Logger, label: str, index: int, total: int, interval: int | None) -> None:
    if interval is None or interval <= 0:
        return
    if index == 1 or index == total or index % interval == 0:
        logger.info("%s: %s/%s", label, index, total)


def _find_header_index(header: list[str], candidates: tuple[str, ...]) -> int | None:
    canonical = [_canonical_name(item) for item in header]
    for candidate in candidates:
        key = _canonical_name(candidate)
        for idx, value in enumerate(canonical):
            if key in value:
                return idx
    return None


def _canonical_name(value: str) -> str:
    return re.sub(r"\s+", "", str(value).strip().lower())


def _read_first_sheet_rows(path: Path) -> list[list[str | float]]:
    with zipfile.ZipFile(path) as archive:
        shared_strings = _read_shared_strings(archive)
        workbook = archive.read("xl/workbook.xml").decode("utf-8")
        sheet_match = re.search(r"<sheet\b[^>]*\br:id=\"([^\"]+)\"", workbook)
        if sheet_match is None:
            return []
        rid = sheet_match.group(1)
        rels_xml = archive.read("xl/_rels/workbook.xml.rels").decode("utf-8")
        targets = {
            match.group(1): match.group(2)
            for match in re.finditer(r"<Relationship\b[^>]*\bId=\"([^\"]+)\"[^>]*\bTarget=\"([^\"]+)\"", rels_xml)
        }
        target = "xl/" + targets[rid].lstrip("/")
        sheet_xml = archive.read(target).decode("utf-8")
        cells: dict[tuple[int, int], str | float] = {}
        max_row = 0
        max_col = 0
        for cell_match in re.finditer(r"<c\b([^>]*)>(.*?)</c>", sheet_xml, flags=re.DOTALL):
            attrs, body = cell_match.groups()
            ref_match = re.search(r"\br=\"([A-Z]+\d+)\"", attrs)
            if ref_match is None:
                continue
            row, col = _cell_ref_to_row_col(ref_match.group(1))
            max_row = max(max_row, row)
            max_col = max(max_col, col)
            value_match = re.search(r"<v>(.*?)</v>", body, flags=re.DOTALL)
            if value_match is None:
                cell_value: str | float = ""
            elif 't="s"' in attrs:
                cell_value = shared_strings[int(value_match.group(1))]
            else:
                try:
                    cell_value = float(value_match.group(1))
                except ValueError:
                    cell_value = value_match.group(1)
            cells[(row, col)] = cell_value
        return [[cells.get((row, col), "") for col in range(1, max_col + 1)] for row in range(1, max_row + 1)]


def _read_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    xml = archive.read("xl/sharedStrings.xml").decode("utf-8")
    strings = []
    for item in re.finditer(r"<si\b[^>]*>(.*?)</si>", xml, flags=re.DOTALL):
        text_parts = re.findall(r"<t[^>]*>(.*?)</t>", item.group(1), flags=re.DOTALL)
        strings.append("".join(_xml_unescape(part) for part in text_parts))
    return strings


def _xml_unescape(value: str) -> str:
    return (
        value.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&apos;", "'")
        .replace("&amp;", "&")
    )


def _cell_ref_to_row_col(ref: str) -> tuple[int, int]:
    match = re.match(r"([A-Z]+)(\d+)", ref)
    if match is None:
        raise ValueError(f"Invalid Excel cell reference: {ref}")
    col = 0
    for char in match.group(1):
        col = col * 26 + ord(char) - ord("A") + 1
    return int(match.group(2)), col
