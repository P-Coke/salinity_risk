from __future__ import annotations

from typing import Iterable

import numpy as np
from rasterio.io import DatasetReader


EXPECTED_ALIASES = {"B", "G", "R", "NIR", "SWIR1", "SWIR2"}


def validate_band_mapping(band_mapping: dict[int, str], dataset_count: int) -> None:
    if not band_mapping:
        raise ValueError("Band mapping is empty.")
    indexes = set(band_mapping)
    aliases = list(band_mapping.values())
    if min(indexes) < 1 or max(indexes) > dataset_count:
        raise ValueError(
            f"Band mapping indexes must stay within 1..{dataset_count}, got {sorted(indexes)}."
        )
    if len(set(aliases)) != len(aliases):
        raise ValueError("Band mapping contains duplicate aliases.")
    missing = EXPECTED_ALIASES - set(aliases)
    if missing:
        raise ValueError(f"Band mapping is missing required aliases: {sorted(missing)}.")


def assert_float32_arrays(arrays: dict[str, np.ndarray], context: str) -> None:
    for name, array in arrays.items():
        if array.dtype != np.float32:
            raise TypeError(f"{context}: array '{name}' must be float32, got {array.dtype}.")


def assert_same_shape(arrays: dict[str, np.ndarray], context: str) -> None:
    shapes = {name: array.shape for name, array in arrays.items()}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"{context}: array shapes are inconsistent: {shapes}.")


def assert_aligned_rasters(datasets: Iterable[DatasetReader], context: str) -> None:
    datasets = list(datasets)
    if not datasets:
        raise ValueError(f"{context}: no rasters provided.")
    reference = datasets[0]
    ref_state = (
        reference.width,
        reference.height,
        str(reference.crs),
        tuple(reference.transform)[:6],
    )
    for dataset in datasets[1:]:
        state = (
            dataset.width,
            dataset.height,
            str(dataset.crs),
            tuple(dataset.transform)[:6],
        )
        if state != ref_state:
            raise ValueError(
                f"{context}: raster alignment mismatch. "
                f"Reference={ref_state}, Current={state}, Path={dataset.name}."
            )
