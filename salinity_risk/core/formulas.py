from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from salinity_risk.core.backend import ArrayBackend

try:
    import numexpr as ne
except Exception:  # pragma: no cover - optional dependency
    ne = None


@dataclass(frozen=True, slots=True)
class FormulaSpec:
    group: str
    full_name: str
    abbr: str
    expression: str
    required_bands: tuple[str, ...]
    direction: str = "positive"


def load_formula_specs(formula_config_path: Path) -> dict[str, tuple[FormulaSpec, ...]]:
    payload = json.loads(formula_config_path.read_text(encoding="utf-8"))
    groups: dict[str, tuple[FormulaSpec, ...]] = {}
    for group, items in payload["groups"].items():
        groups[group] = tuple(
            FormulaSpec(
                group=group,
                full_name=item["full_name"],
                abbr=item["abbr"],
                expression=item["expression"],
                required_bands=tuple(item["required_bands"]),
                direction=item.get("direction", "positive"),
            )
            for item in items
        )
    return groups


def safe_divide(numerator, denominator, eps: float, backend: ArrayBackend):
    valid = backend.isfinite(numerator) & backend.isfinite(denominator) & (backend.abs(denominator) >= eps)
    out = backend.full(numerator.shape, backend.xp.nan)
    backend.divide(numerator, denominator, out=out, where=valid)
    return backend.astype_float32(out), valid


class FormulaEvaluator:
    _SUPPORTED_FUNCTIONS = {"sqrt"}

    def __init__(self, expression: str) -> None:
        normalized = expression.replace("^", "**")
        self.expression = normalized
        self.tree = ast.parse(normalized, mode="eval")
        self.division_guards = tuple(ast.unparse(node.right) for node in ast.walk(self.tree) if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div))

    def evaluate(self, bands: dict[str, np.ndarray], eps: float, backend: ArrayBackend, cpu_formula_engine: str = "auto"):
        if not backend.is_gpu and self._should_use_numexpr(cpu_formula_engine):
            return self._evaluate_numexpr(bands, eps)
        result = self._eval_node(self.tree.body, bands, eps, backend)
        if isinstance(result, tuple):
            array, valid = result
        else:
            array = backend.astype_float32(result)
            valid = backend.isfinite(array)
        valid &= backend.isfinite(array)
        return backend.astype_float32(array), valid

    def _should_use_numexpr(self, cpu_formula_engine: str) -> bool:
        if cpu_formula_engine == "numpy":
            return False
        if cpu_formula_engine == "numexpr":
            if ne is None:
                raise RuntimeError("cpu_formula_engine='numexpr' requires the numexpr package.")
            return True
        return ne is not None

    def _evaluate_numexpr(self, bands: dict[str, np.ndarray], eps: float):
        if ne is None:
            raise RuntimeError("numexpr backend requested but numexpr is not installed.")
        local_dict = {name: np.asarray(value, dtype=np.float32) for name, value in bands.items()}
        first_band = next(iter(local_dict.values()))
        valid = np.ones(first_band.shape, dtype=bool)
        for value in local_dict.values():
            valid &= np.isfinite(value)
        for expr in self.division_guards:
            denominator = ne.evaluate(expr, local_dict=local_dict).astype(np.float32, copy=False)
            valid &= np.isfinite(denominator)
            valid &= np.abs(denominator) >= np.float32(eps)
        array = ne.evaluate(self.expression, local_dict=local_dict).astype(np.float32, copy=False)
        valid &= np.isfinite(array)
        return array, valid

    def _eval_node(self, node: ast.AST, bands: dict[str, np.ndarray], eps: float, backend: ArrayBackend) -> Any:
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, bands, eps, backend)
            right = self._eval_node(node.right, bands, eps, backend)
            if isinstance(node.op, ast.Add):
                return self._binary_op(left, right, lambda a, b: a + b, backend)
            if isinstance(node.op, ast.Sub):
                return self._binary_op(left, right, lambda a, b: a - b, backend)
            if isinstance(node.op, ast.Mult):
                return self._binary_op(left, right, lambda a, b: a * b, backend)
            if isinstance(node.op, ast.Div):
                left_value = left[0] if isinstance(left, tuple) else left
                right_value = right[0] if isinstance(right, tuple) else right
                return safe_divide(left_value, right_value, eps, backend)
            if isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant):
                    raise ValueError("Only constant exponents are supported.")
                exponent = backend.xp.float32(node.right.value)
                left_value = left[0] if isinstance(left, tuple) else left
                value = backend.power(left_value, exponent)
                valid = self._combine_valid(left, right, backend=backend) & backend.isfinite(value)
                return backend.astype_float32(value), valid
            raise ValueError(f"Unsupported binary operator: {ast.dump(node.op)}")
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand, bands, eps, backend)
            operand_value = operand[0] if isinstance(operand, tuple) else operand
            valid = self._combine_valid(operand, backend=backend)
            if isinstance(node.op, ast.USub):
                value = -operand_value
            elif isinstance(node.op, ast.UAdd):
                value = operand_value
            else:
                raise ValueError(f"Unsupported unary operator: {ast.dump(node.op)}")
            return backend.astype_float32(value), valid
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self._SUPPORTED_FUNCTIONS:
                raise ValueError(f"Unsupported function call: {ast.dump(node.func)}")
            if len(node.args) != 1 or node.keywords:
                raise ValueError("Supported functions require exactly one positional argument.")
            argument = self._eval_node(node.args[0], bands, eps, backend)
            argument_value = argument[0] if isinstance(argument, tuple) else argument
            valid = self._combine_valid(argument, backend=backend)
            if node.func.id == "sqrt":
                value = backend.sqrt(argument_value)
                valid &= argument_value >= 0
                valid &= backend.isfinite(value)
                return backend.astype_float32(value), valid
            raise ValueError(f"Unsupported function call: {node.func.id}")
        if isinstance(node, ast.Name):
            return backend.astype_float32(bands[node.id]), backend.isfinite(bands[node.id])
        if isinstance(node, ast.Constant):
            return backend.xp.float32(node.value)
        raise ValueError(f"Unsupported expression node: {ast.dump(node)}")

    def _binary_op(self, left: Any, right: Any, op, backend: ArrayBackend):
        left_value = left[0] if isinstance(left, tuple) else left
        right_value = right[0] if isinstance(right, tuple) else right
        valid = self._combine_valid(left, right, backend=backend)
        value = backend.astype_float32(op(left_value, right_value))
        return value, valid

    def _combine_valid(self, *operands: Any, backend: ArrayBackend):
        masks = []
        for operand in operands:
            if isinstance(operand, tuple):
                _, valid = operand
                masks.append(valid)
            elif hasattr(operand, "shape"):
                masks.append(backend.isfinite(operand))
        if not masks:
            raise ValueError("No array operands found while combining valid masks.")
        valid = masks[0].copy()
        for mask in masks[1:]:
            valid &= mask
        return valid
