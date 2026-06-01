from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class ArrayBackend:
    name: str
    xp: object
    is_gpu: bool
    device_id: int = 0

    def to_device(self, array: np.ndarray):
        if self.is_gpu:
            return self.xp.asarray(array, dtype=self.xp.float32)
        return array.astype(np.float32, copy=False)

    def from_bool_mask(self, mask: np.ndarray):
        if self.is_gpu:
            return self.xp.asarray(mask, dtype=self.xp.bool_)
        return np.asarray(mask, dtype=bool)

    def to_cpu(self, array) -> np.ndarray:
        if self.is_gpu:
            return self.xp.asnumpy(array).astype(np.float32, copy=False)
        return np.asarray(array, dtype=np.float32)

    def mask_to_cpu(self, mask) -> np.ndarray:
        if self.is_gpu:
            return self.xp.asnumpy(mask).astype(bool, copy=False)
        return np.asarray(mask, dtype=bool)

    def scalar_to_cpu(self, value) -> float:
        if self.is_gpu:
            return float(self.xp.asnumpy(value))
        return float(value)

    def bool_any(self, value) -> bool:
        if self.is_gpu:
            return bool(self.xp.asnumpy(self.xp.any(value)))
        return bool(np.any(value))

    def count_nonzero(self, value) -> int:
        if self.is_gpu:
            return int(self.xp.asnumpy(self.xp.count_nonzero(value)))
        return int(np.count_nonzero(value))

    def zeros_like(self, value):
        return self.xp.zeros_like(value, dtype=self.xp.float32)

    def full(self, shape, fill_value):
        return self.xp.full(shape, fill_value, dtype=self.xp.float32)

    def divide(self, numerator, denominator, out, where):
        if self.is_gpu:
            divided = self.astype_float32(numerator / denominator)
            out[where] = divided[where]
            return out
        self.xp.divide(numerator, denominator, out=out, where=where)
        return out

    def power(self, value, exponent):
        return self.xp.power(value, exponent, dtype=self.xp.float32)

    def sqrt(self, value):
        return self.xp.sqrt(value, dtype=self.xp.float32)

    def clip(self, value, lower, upper):
        return self.xp.clip(value, lower, upper)

    def isfinite(self, value):
        return self.xp.isfinite(value)

    def abs(self, value):
        return self.xp.abs(value)

    def tensordot(self, left, right):
        return self.xp.tensordot(left, right, axes=(0, 0)).astype(self.xp.float32, copy=False)

    def std(self, value, axis, ddof):
        return self.xp.std(value, axis=axis, ddof=ddof).astype(self.xp.float32, copy=False)

    def corrcoef(self, value):
        return self.xp.corrcoef(value, rowvar=False).astype(self.xp.float32, copy=False)

    def nan_to_num(self, value, nan):
        return self.xp.nan_to_num(value, nan=nan)

    def fill_diagonal(self, value, diagonal):
        self.xp.fill_diagonal(value, diagonal)

    def sum(self, value, axis=None):
        return self.xp.sum(value, axis=axis, dtype=self.xp.float32)

    def astype_float32(self, value):
        return value.astype(self.xp.float32, copy=False)


def resolve_backend(name: str, device_id: int = 0) -> ArrayBackend:
    normalized = name.lower()
    if normalized == "cupy":
        try:
            import cupy as cp  # type: ignore

            cp.cuda.Device(device_id).use()
            return ArrayBackend(name="cupy", xp=cp, is_gpu=True, device_id=device_id)
        except Exception:
            return ArrayBackend(name="numpy", xp=np, is_gpu=False, device_id=0)
    return ArrayBackend(name="numpy", xp=np, is_gpu=False, device_id=0)
