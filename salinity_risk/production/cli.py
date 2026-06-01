from __future__ import annotations

import argparse
from pathlib import Path

from salinity_risk.logging_setup import setup_logging
from salinity_risk.production.annual import load_annual_plan, run_annual_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Production orchestration for salinity-risk workflows.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    annual = subparsers.add_parser("annual")
    annual.add_argument("--plan", type=Path, required=True, help="Path to annual production plan JSON.")
    annual.add_argument("--log-file", type=Path, default=Path("annual_pipeline.log"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logger = setup_logging(args.log_file)
    if args.command == "annual":
        plan = load_annual_plan(args.plan)
        run_annual_pipeline(plan, logger)


if __name__ == "__main__":
    main()
