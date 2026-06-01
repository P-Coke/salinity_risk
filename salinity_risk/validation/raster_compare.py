from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio

from salinity_risk.core.validators import assert_aligned_rasters
from salinity_risk.io.raster_io import iter_windows


@dataclass(frozen=True, slots=True)
class RasterCompareResult:
    reference_path: str
    candidate_path: str
    valid_pixel_count: int
    nodata_mismatch_count: int
    max_abs_diff: float
    mean_abs_diff: float
    rmse: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def compare_rasters(
    reference_path: Path,
    candidate_path: Path,
    tile_size: int | None = 2048,
    nodata_value: float = -9999.0,
) -> RasterCompareResult:
    valid_count = 0
    nodata_mismatch = 0
    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0

    with rasterio.open(reference_path) as reference, rasterio.open(candidate_path) as candidate:
        assert_aligned_rasters([reference, candidate], "raster consistency comparison")
        if reference.count != 1 or candidate.count != 1:
            raise ValueError("Raster consistency comparison expects single-band rasters.")

        for _, window in iter_windows(reference, tile_size):
            ref = reference.read(1, window=window).astype(np.float32, copy=False)
            cur = candidate.read(1, window=window).astype(np.float32, copy=False)
            ref_valid = np.isfinite(ref) & (ref != np.float32(nodata_value))
            cur_valid = np.isfinite(cur) & (cur != np.float32(nodata_value))
            nodata_mismatch += int(np.count_nonzero(ref_valid != cur_valid))
            valid = ref_valid & cur_valid
            if not np.any(valid):
                continue
            diff = np.abs(ref[valid] - cur[valid]).astype(np.float64, copy=False)
            valid_count += int(diff.size)
            max_abs = max(max_abs, float(np.max(diff)))
            sum_abs += float(np.sum(diff))
            sum_sq += float(np.sum(diff * diff))

    mean_abs = sum_abs / valid_count if valid_count else float("nan")
    rmse = float(np.sqrt(sum_sq / valid_count)) if valid_count else float("nan")
    return RasterCompareResult(
        reference_path=str(reference_path),
        candidate_path=str(candidate_path),
        valid_pixel_count=valid_count,
        nodata_mismatch_count=nodata_mismatch,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        rmse=rmse,
    )
