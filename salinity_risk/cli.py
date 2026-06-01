from __future__ import annotations

import argparse
from pathlib import Path

from .config import PipelineConfig, load_config
from .core.exporter import export_group_cache
from .core.formulas import load_formula_specs
from .core.critic import synthesize_group, synthesize_group_collection
from .core.index_calculator import (
    compute_group_indices,
    compute_group_indices_collection,
    compute_groups_indices_shared,
    compute_groups_indices_collection_shared,
    first_pass_only_group_indices,
)
from .logging_setup import setup_logging
from .runtime import pipeline_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="B1/B2 salinization pipeline")
    parser.add_argument("--config", type=Path, help="Path to JSON pipeline config.")
    parser.add_argument("--input", type=Path, default=Path("img_htgy21_com_kongque_32bit.tif"))
    parser.add_argument("--formula-config", type=Path, default=Path("config/formulas.json"))
    parser.add_argument("--output-root", type=Path, default=Path("output"))
    parser.add_argument("--log-file", type=Path, default=Path("ecomonitor.log"))
    parser.add_argument("--run-name", type=str)
    parser.add_argument("--input-value-mode", choices=("reflectance", "uint16"), default="reflectance")
    parser.add_argument("--compute-backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--cpu-formula-engine", choices=("auto", "numpy", "numexpr"), default="auto")
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer1-execution-mode", choices=("per_group", "per_index", "group_batch", "shared_multi_group_batch"), default="group_batch")

    subparsers = parser.add_subparsers(dest="command", required=True)
    compute_parser = subparsers.add_parser("compute-indices")
    compute_parser.add_argument("--group", default="all")
    compute_parser.add_argument("--groups", nargs="*")

    first_pass_parser = subparsers.add_parser("first-pass-only")
    first_pass_parser.add_argument("--group", default="all")
    first_pass_parser.add_argument("--groups", nargs="*")

    critic_parser = subparsers.add_parser("synthesize-critic")
    critic_parser.add_argument("--group", default="all")
    critic_parser.add_argument("--groups", nargs="*")

    export_parser = subparsers.add_parser("export-cache")
    export_parser.add_argument("--group", required=True)
    export_parser.add_argument("--kind", choices=("normalized", "clipped_raw"), required=True)
    export_parser.add_argument("--indices", nargs="*")
    export_parser.add_argument("--output-dir", type=Path)
    return parser


def build_config(args: argparse.Namespace) -> PipelineConfig:
    if args.config:
        config = load_config(args.config)
        if args.run_name:
            config.run_name = args.run_name
        return config
    input_collection_mode = "directory" if args.input.exists() and args.input.is_dir() else "single"
    return PipelineConfig(
        input_path=args.input,
        formula_config_path=args.formula_config,
        output_root=args.output_root,
        log_path=args.log_file,
        run_name=args.run_name or PipelineConfig.__dataclass_fields__["run_name"].default_factory(),
        input_collection_mode=input_collection_mode,
        input_value_mode=args.input_value_mode,
        compute_backend=args.compute_backend,
        cpu_formula_engine=args.cpu_formula_engine,
        sample_size=args.sample_size,
        random_seed=args.seed,
        layer1_execution_mode=args.layer1_execution_mode,
    )


def resolve_groups(config: PipelineConfig, requested_group: str, requested_groups: list[str] | None = None) -> tuple[str, ...]:
    available_groups = tuple(load_formula_specs(config.formula_config_path).keys())
    if requested_groups:
        invalid = [group for group in requested_groups if group not in available_groups]
        if invalid:
            raise ValueError(
                f"Unknown groups {invalid}. Available groups: {', '.join(available_groups)}."
            )
        return tuple(requested_groups)
    if requested_group == "all":
        if config.enabled_groups:
            invalid = [group for group in config.enabled_groups if group not in available_groups]
            if invalid:
                raise ValueError(
                    f"Config enabled_groups contains unknown groups {invalid}. Available groups: {', '.join(available_groups)}."
                )
            return tuple(config.enabled_groups)
        return available_groups
    if requested_group not in available_groups:
        raise ValueError(
            f"Unknown group '{requested_group}'. Available groups: {', '.join(available_groups)}."
        )
    return (requested_group,)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = build_config(args)
    logger = setup_logging(config.log_path)

    try:
        with pipeline_runtime(config):
            groups = resolve_groups(
                config,
                args.group if args.command != "export-cache" else args.group,
                getattr(args, "groups", None),
            )
            input_paths = config.resolve_input_paths()
            use_global_collection = len(input_paths) > 1 and config.collection_consistency == "global"
            if args.command == "compute-indices":
                if config.layer1_execution_mode == "shared_multi_group_batch" and len(groups) > 1:
                    if use_global_collection:
                        compute_groups_indices_collection_shared(config, groups, input_paths, logger)
                    else:
                        for input_path in input_paths:
                            tile_config = config.with_input_path(input_path)
                            logger.info("Tile workflow start: %s", input_path)
                            compute_groups_indices_shared(tile_config, groups, logger)
                elif use_global_collection:
                    for group in groups:
                        compute_group_indices_collection(config, group, input_paths, logger)
                else:
                    for input_path in input_paths:
                        tile_config = config.with_input_path(input_path)
                        logger.info("Tile workflow start: %s", input_path)
                        for group in groups:
                            compute_group_indices(tile_config, group, logger)
            elif args.command == "first-pass-only":
                if len(input_paths) != 1:
                    raise ValueError("first-pass-only currently requires a single resolved input raster.")
                tile_config = config.with_input_path(input_paths[0])
                logger.info("Tile workflow start: %s", input_paths[0])
                for group in groups:
                    first_pass_only_group_indices(tile_config, group, logger)
            elif args.command == "synthesize-critic":
                if use_global_collection:
                    for group in groups:
                        synthesize_group_collection(config, group, input_paths, logger)
                else:
                    for input_path in input_paths:
                        tile_config = config.with_input_path(input_path)
                        logger.info("Tile workflow start: %s", input_path)
                        for group in groups:
                            synthesize_group(tile_config, group, logger)
            elif args.command == "export-cache":
                if len(input_paths) != 1:
                    raise ValueError("export-cache currently requires a single resolved input raster.")
                export_group_cache(config.with_input_path(input_paths[0]), args.group, logger, args.kind, args.indices, args.output_dir)
    except Exception:
        logger.exception("Pipeline failed")
        raise


if __name__ == "__main__":
    main()
