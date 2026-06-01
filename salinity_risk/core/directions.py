from __future__ import annotations

import numpy as np

from salinity_risk.core.formulas import FormulaSpec


POSITIVE_DIRECTIONS = {"positive", "forward"}
NEGATIVE_DIRECTIONS = {"negative", "reverse", "inverse"}


def normalize_direction(direction: str | None) -> str:
    normalized = (direction or "positive").strip().lower()
    if normalized in POSITIVE_DIRECTIONS:
        return "positive"
    if normalized in NEGATIVE_DIRECTIONS:
        return "negative"
    raise ValueError(f"Unsupported indicator direction: {direction!r}.")


def apply_direction_to_normalized(values: np.ndarray, direction: str | None) -> np.ndarray:
    normalized = normalize_direction(direction)
    if normalized == "positive":
        return values
    return np.float32(1.0) - values


def apply_directions_to_stack(stack_values: np.ndarray, specs: tuple[FormulaSpec, ...]) -> np.ndarray:
    if stack_values.shape[0] != len(specs):
        raise ValueError(
            f"Stack band count ({stack_values.shape[0]}) does not match formula count ({len(specs)})."
        )
    for idx, spec in enumerate(specs):
        stack_values[idx] = apply_direction_to_normalized(stack_values[idx], spec.direction)
    return stack_values


def direction_map(specs: tuple[FormulaSpec, ...]) -> dict[str, str]:
    return {spec.abbr: normalize_direction(spec.direction) for spec in specs}
