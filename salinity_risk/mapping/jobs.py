from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from salinity_risk.config import DEFAULT_SUMMARY_NAMES
from salinity_risk.core.formulas import load_formula_specs
from salinity_risk.mapping.templates import get_template_spec


@dataclass(frozen=True, slots=True)
class MapExportJob:
    year: str
    group: str
    abbreviation: str
    raster_path: Path
    output_mxd_path: Path
    output_png_path: Path
    template_key: str
    template_path: Path
    title_index: str | None = None
    legend_title: str | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        for key in ("raster_path", "output_mxd_path", "output_png_path", "template_path"):
            payload[key] = str(payload[key])
        return payload


def _index_raster_name(abbr: str, year: str, year_suffix: bool) -> str:
    suffix = f"_{year}" if year_suffix else ""
    return f"{abbr}_norm{suffix}.tif"


def _summary_raster_name(summary_name: str, year: str, year_suffix: bool) -> str:
    suffix = f"_{year}" if year_suffix else ""
    return f"{summary_name}_norm{suffix}.tif"


def build_group_map_jobs(
    *,
    raster_root: Path,
    output_root: Path | None,
    formula_config_path: Path,
    group: str,
    years: tuple[str, ...],
    year_suffix: bool,
    include_indices: bool = True,
    include_composite: bool = True,
    summary_name: str | None = None,
    composite_legend_title: str | None = None,
) -> tuple[MapExportJob, ...]:
    specs = load_formula_specs(formula_config_path)[group]
    summary = summary_name or DEFAULT_SUMMARY_NAMES[group]
    target_root = output_root or raster_root
    index_template = get_template_spec("index_continuous")
    composite_key = "b2_composite" if group == "B2" else "b1_composite"
    composite_template = get_template_spec(composite_key)
    legend_title = composite_legend_title or composite_template.legend_title

    jobs: list[MapExportJob] = []
    for year in years:
        year_raster_dir = raster_root / year / group
        year_output_dir = target_root / year / group / "map"
        if include_indices:
            for spec in specs:
                stem = f"{spec.abbr}_norm_{year}"
                jobs.append(
                    MapExportJob(
                        year=year,
                        group=group,
                        abbreviation=spec.abbr,
                        raster_path=year_raster_dir / _index_raster_name(spec.abbr, year, year_suffix),
                        output_mxd_path=year_output_dir / f"{stem}.mxd",
                        output_png_path=year_output_dir / f"{stem}.png",
                        template_key=index_template.key,
                        template_path=index_template.path,
                        title_index=spec.abbr,
                    )
                )
        if include_composite:
            stem = f"{summary}_norm_{year}"
            jobs.append(
                MapExportJob(
                    year=year,
                    group=group,
                    abbreviation=summary,
                    raster_path=year_raster_dir / _summary_raster_name(summary, year, year_suffix),
                    output_mxd_path=year_output_dir / f"{stem}.mxd",
                    output_png_path=year_output_dir / f"{stem}.png",
                    template_key=composite_template.key,
                    template_path=composite_template.path,
                    legend_title=legend_title,
                )
            )
    return tuple(jobs)


def validate_map_jobs(jobs: tuple[MapExportJob, ...], require_rasters: bool = True) -> None:
    missing_templates = sorted({str(job.template_path) for job in jobs if not job.template_path.exists()})
    if missing_templates:
        raise FileNotFoundError("Missing map templates:\n" + "\n".join(missing_templates))
    if require_rasters:
        missing_rasters = [str(job.raster_path) for job in jobs if not job.raster_path.exists()]
        if missing_rasters:
            raise FileNotFoundError("Missing map rasters:\n" + "\n".join(missing_rasters))


def write_map_jobs(jobs: tuple[MapExportJob, ...], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([job.to_dict() for job in jobs], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def load_map_jobs(path: Path) -> tuple[MapExportJob, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        MapExportJob(
            year=str(item["year"]),
            group=str(item["group"]),
            abbreviation=str(item["abbreviation"]),
            raster_path=Path(str(item["raster_path"])),
            output_mxd_path=Path(str(item["output_mxd_path"])),
            output_png_path=Path(str(item["output_png_path"])),
            template_key=str(item["template_key"]),
            template_path=Path(str(item["template_path"])),
            title_index=item.get("title_index"),
            legend_title=item.get("legend_title"),
        )
        for item in payload
    )


def validate_map_outputs(jobs: tuple[MapExportJob, ...], min_png_bytes: int = 100_000) -> None:
    missing: list[str] = []
    invalid: list[str] = []
    for job in jobs:
        if not job.output_mxd_path.exists():
            missing.append(str(job.output_mxd_path))
        if not job.output_png_path.exists():
            missing.append(str(job.output_png_path))
            continue
        if job.output_png_path.stat().st_size < min_png_bytes:
            invalid.append(f"{job.output_png_path} is smaller than {min_png_bytes} bytes")
            continue
        with job.output_png_path.open("rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                invalid.append(f"{job.output_png_path} is not a valid PNG file")
    if missing:
        raise FileNotFoundError("Missing map outputs:\n" + "\n".join(missing))
    if invalid:
        raise ValueError("Invalid map outputs:\n" + "\n".join(invalid))
