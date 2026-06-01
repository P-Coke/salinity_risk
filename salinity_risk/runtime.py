from __future__ import annotations

from contextlib import contextmanager

import rasterio

try:
    import numexpr as ne
except Exception:  # pragma: no cover - optional dependency
    ne = None


@contextmanager
def pipeline_runtime(config):
    env_kwargs: dict[str, object] = {}
    if getattr(config, "gdal_num_threads", None):
        env_kwargs["GDAL_NUM_THREADS"] = str(config.gdal_num_threads)
    if getattr(config, "gdal_cachemax_mb", None) is not None:
        env_kwargs["GDAL_CACHEMAX"] = int(config.gdal_cachemax_mb)

    previous_numexpr_threads = None
    if ne is not None and getattr(config, "numexpr_threads", None) is not None:
        try:
            previous_numexpr_threads = ne.get_num_threads()
            ne.set_num_threads(int(config.numexpr_threads))
        except Exception:
            previous_numexpr_threads = None

    with rasterio.Env(**env_kwargs):
        try:
            yield
        finally:
            if ne is not None and previous_numexpr_threads is not None:
                try:
                    ne.set_num_threads(previous_numexpr_threads)
                except Exception:
                    pass
