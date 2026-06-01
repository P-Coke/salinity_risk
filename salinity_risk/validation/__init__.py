"""Validation helpers for production consistency checks."""

from .raster_compare import RasterCompareResult, compare_rasters

__all__ = ["RasterCompareResult", "compare_rasters"]
