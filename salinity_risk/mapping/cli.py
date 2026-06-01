from __future__ import annotations

import argparse
from pathlib import Path

from salinity_risk.mapping.jobs import (
    build_group_map_jobs,
    load_map_jobs,
    validate_map_jobs,
    validate_map_outputs,
    write_map_jobs,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build auditable map-export job plans.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_plan = subparsers.add_parser("build-plan")
    build_plan.add_argument("--raster-root", type=Path, required=True)
    build_plan.add_argument("--output-root", type=Path)
    build_plan.add_argument("--formula-config", type=Path, default=Path("config/formulas.json"))
    build_plan.add_argument("--group", required=True)
    build_plan.add_argument("--years", nargs="+", required=True)
    build_plan.add_argument("--year-suffix", action=argparse.BooleanOptionalAction, default=True)
    build_plan.add_argument("--skip-indices", action="store_true")
    build_plan.add_argument("--skip-composite", action="store_true")
    build_plan.add_argument("--summary-name")
    build_plan.add_argument("--composite-legend-title")
    build_plan.add_argument("--allow-missing-rasters", action="store_true")
    build_plan.add_argument("--output-json", type=Path, required=True)

    validate = subparsers.add_parser("validate-outputs")
    validate.add_argument("--plan", type=Path, required=True)
    validate.add_argument("--min-png-bytes", type=int, default=100_000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "build-plan":
        jobs = build_group_map_jobs(
            raster_root=args.raster_root,
            output_root=args.output_root,
            formula_config_path=args.formula_config,
            group=args.group,
            years=tuple(args.years),
            year_suffix=args.year_suffix,
            include_indices=not args.skip_indices,
            include_composite=not args.skip_composite,
            summary_name=args.summary_name,
            composite_legend_title=args.composite_legend_title,
        )
        validate_map_jobs(jobs, require_rasters=not args.allow_missing_rasters)
        write_map_jobs(jobs, args.output_json)
        print(f"Wrote {len(jobs)} map export jobs to {args.output_json}")
    elif args.command == "validate-outputs":
        jobs = load_map_jobs(args.plan)
        validate_map_outputs(jobs, min_png_bytes=args.min_png_bytes)
        print(f"Validated {len(jobs)} map outputs from {args.plan}")


if __name__ == "__main__":
    main()
