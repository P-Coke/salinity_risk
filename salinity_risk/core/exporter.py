from __future__ import annotations

import logging
from pathlib import Path

from salinity_risk.config import PipelineConfig
from salinity_risk.core.formulas import load_formula_specs
from salinity_risk.io.cache_io import export_cache_dataset_to_tif


def export_group_cache(
    config: PipelineConfig,
    group: str,
    logger: logging.Logger,
    export_kind: str,
    abbreviations: list[str] | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    specs = load_formula_specs(config.formula_config_path)[group]
    available = {spec.abbr: spec for spec in specs}
    selected = abbreviations or list(available.keys())
    if missing := [abbr for abbr in selected if abbr not in available]:
        raise ValueError(f"Unknown abbreviations for {group}: {', '.join(missing)}")

    export_root = output_dir or (config.layer1_group_dir(group) / "exports" / export_kind)
    export_root.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for abbr in selected:
        suffix = "norm_float32" if export_kind == "normalized" else "clipped_raw_float32"
        output_path = export_root / f"{abbr}_{suffix}.tif"
        export_cache_dataset_to_tif(config, group, abbr, export_kind, output_path)
        outputs.append(output_path)
        logger.info("Exported %s %s %s to %s", group, abbr, export_kind, output_path)
    return outputs
