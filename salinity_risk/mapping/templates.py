from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


@dataclass(frozen=True, slots=True)
class MapTemplateSpec:
    key: str
    path: Path
    placeholders: tuple[str, ...]
    legend_title: str | None = None


TEMPLATES: dict[str, MapTemplateSpec] = {
    "index_continuous": MapTemplateSpec(
        key="index_continuous",
        path=TEMPLATE_DIR / "B1_INDEX_MASTER_SAIO_STYLE.mxd",
        placeholders=("YEAR", "INDEX"),
    ),
    "b1_composite": MapTemplateSpec(
        key="b1_composite",
        path=TEMPLATE_DIR / "B1_CSI_MASTER_STYLE.mxd",
        placeholders=("YEAR",),
        legend_title="综合盐分指数",
    ),
    "b2_composite": MapTemplateSpec(
        key="b2_composite",
        path=TEMPLATE_DIR / "B1_CSI_MASTER_STYLE.mxd",
        placeholders=("YEAR",),
        legend_title="综合土壤指数",
    ),
}


def get_template_spec(key: str) -> MapTemplateSpec:
    try:
        spec = TEMPLATES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown map template key: {key}") from exc
    if not spec.path.exists():
        raise FileNotFoundError(f"Map template is not available: {spec.path}")
    return spec
