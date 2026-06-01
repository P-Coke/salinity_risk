from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from salinity_risk.core.formulas import load_formula_specs


@dataclass(frozen=True, slots=True)
class AnnualYearSpec:
    year: str
    source_path: Path
    run_name: str | None = None


@dataclass(frozen=True, slots=True)
class AnnualPipelinePlan:
    project_root: Path
    python_executable: Path
    base_config_path: Path
    local_root: Path
    final_root: Path
    group: str
    years: tuple[AnnualYearSpec, ...]
    output_year_suffix: bool = True
    wait_for_source: bool = True
    wait_poll_seconds: int = 300
    config_overrides: dict[str, object] = field(default_factory=dict)


def load_annual_plan(path: Path) -> AnnualPipelinePlan:
    payload = json.loads(path.read_text(encoding="utf-8"))
    years = tuple(
        AnnualYearSpec(
            year=str(item["year"]),
            source_path=Path(str(item["source_path"])),
            run_name=item.get("run_name"),
        )
        for item in payload["years"]
    )
    return AnnualPipelinePlan(
        project_root=Path(str(payload["project_root"])),
        python_executable=Path(str(payload["python_executable"])),
        base_config_path=Path(str(payload["base_config_path"])),
        local_root=Path(str(payload["local_root"])),
        final_root=Path(str(payload["final_root"])),
        group=str(payload["group"]),
        years=years,
        output_year_suffix=bool(payload.get("output_year_suffix", True)),
        wait_for_source=bool(payload.get("wait_for_source", True)),
        wait_poll_seconds=int(payload.get("wait_poll_seconds", 300)),
        config_overrides=dict(payload.get("config_overrides", {})),
    )


def clean_workdirs(local_root: Path) -> None:
    for name in ("input", "output", "logs", "configs"):
        path = local_root / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def wait_for_complete_source(path: Path, poll_seconds: int, logger: logging.Logger) -> None:
    while True:
        marker = path.with_suffix(path.suffix + ".baiduyun.p.downloading")
        if path.exists() and path.suffix.lower() == ".tif" and not marker.exists():
            return
        logger.info("Waiting for source raster to become complete: %s", path)
        time.sleep(poll_seconds)


def prepare_local_input(local_root: Path, year: str, source_path: Path) -> Path:
    dst = local_root / "input" / f"{year}.tif"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_path, dst)
    tfw = source_path.with_suffix(".tfw")
    if tfw.exists():
        shutil.copy2(tfw, dst.with_suffix(".tfw"))
    return dst


def build_year_config(plan: AnnualPipelinePlan, spec: AnnualYearSpec, local_input: Path) -> Path:
    base = json.loads(plan.base_config_path.read_text(encoding="utf-8"))
    run_name = spec.run_name or f"{plan.group.lower()}_{spec.year}_annual"
    payload = dict(base)
    payload.update(
        {
            "input_path": str(local_input),
            "output_root": str(plan.local_root / "output"),
            "log_path": str(plan.local_root / "logs" / f"ecomonitor_{spec.year}_{plan.group.lower()}.log"),
            "run_name": run_name,
            "enabled_groups": [plan.group],
        }
    )
    payload.update(plan.config_overrides)
    config_path = plan.local_root / "configs" / f"{spec.year}_{plan.group.lower()}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return config_path


def run_cli(plan: AnnualPipelinePlan, config_path: Path, command: str, logger: logging.Logger) -> None:
    cmd = [str(plan.python_executable), "-m", "salinity_risk.cli", "--config", str(config_path), command, "--group", plan.group]
    logger.info("RUN: %s", " ".join(cmd))
    result = subprocess.run(cmd, cwd=str(plan.project_root))
    logger.info("EXIT %s: %s", result.returncode, " ".join(cmd))
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")


def expected_summary_name(base_config_path: Path, group: str) -> str:
    payload = json.loads(base_config_path.read_text(encoding="utf-8"))
    return payload.get("summary_names", {}).get(group, {"B1": "CSI", "B2": "CSOIL", "B3": "CVEG"}.get(group, group))


def _formula_config_path(plan: AnnualPipelinePlan) -> Path:
    payload = json.loads(plan.base_config_path.read_text(encoding="utf-8"))
    path = Path(str(payload["formula_config_path"]))
    return path if path.is_absolute() else plan.project_root / path


def _group_formula_specs(plan: AnnualPipelinePlan):
    return load_formula_specs(_formula_config_path(plan))[plan.group]


def final_tif_name(stem: str, year: str, year_suffix: bool) -> str:
    return f"{stem}_{year}.tif" if year_suffix else f"{stem}.tif"


def copy_outputs(plan: AnnualPipelinePlan, spec: AnnualYearSpec) -> Path:
    local_input = plan.local_root / "input" / f"{spec.year}.tif"
    run_name = spec.run_name or f"{plan.group.lower()}_{spec.year}_annual"
    layer1_dir = plan.local_root / "output" / "layer1" / local_input.stem / run_name / plan.group
    layer2_dir = plan.local_root / "output" / "layer2" / local_input.stem / run_name / plan.group
    report_l1 = plan.local_root / "output" / "reports" / "layer1" / local_input.stem / run_name / f"{plan.group}_index_stats.csv"
    report_l2_csv = plan.local_root / "output" / "reports" / "layer2" / local_input.stem / run_name / f"{plan.group}_critic_weights.csv"
    report_l2_json = plan.local_root / "output" / "reports" / "layer2" / local_input.stem / run_name / f"{plan.group}_critic_weights.json"

    specs = _group_formula_specs(plan)
    summary = expected_summary_name(plan.base_config_path, plan.group)
    target_dir = plan.final_root / spec.year / plan.group
    target_dir.mkdir(parents=True, exist_ok=True)

    missing: list[Path] = []
    for formula in specs:
        src = layer1_dir / f"{formula.abbr}_norm.tif"
        if not src.exists():
            missing.append(src)
            continue
        shutil.copy2(src, target_dir / final_tif_name(f"{formula.abbr}_norm", spec.year, plan.output_year_suffix))

    summary_src = layer2_dir / f"{summary}_norm.tif"
    for path in (summary_src, report_l1, report_l2_csv, report_l2_json):
        if not path.exists():
            missing.append(path)
    if missing:
        raise FileNotFoundError("Missing annual outputs:\n" + "\n".join(str(path) for path in missing))

    shutil.copy2(summary_src, target_dir / final_tif_name(f"{summary}_norm", spec.year, plan.output_year_suffix))
    shutil.copy2(report_l1, target_dir / f"{plan.group}_index_stats.csv")
    shutil.copy2(report_l2_csv, target_dir / f"{plan.group}_critic_weights.csv")
    shutil.copy2(report_l2_json, target_dir / f"{plan.group}_critic_weights.json")
    return target_dir


def verify_final_outputs(plan: AnnualPipelinePlan, spec: AnnualYearSpec) -> None:
    target_dir = plan.final_root / spec.year / plan.group
    specs = _group_formula_specs(plan)
    summary = expected_summary_name(plan.base_config_path, plan.group)
    expected = [target_dir / final_tif_name(f"{formula.abbr}_norm", spec.year, plan.output_year_suffix) for formula in specs]
    expected.extend(
        [
            target_dir / final_tif_name(f"{summary}_norm", spec.year, plan.output_year_suffix),
            target_dir / f"{plan.group}_index_stats.csv",
            target_dir / f"{plan.group}_critic_weights.csv",
            target_dir / f"{plan.group}_critic_weights.json",
        ]
    )
    missing = [path for path in expected if not path.exists() or path.stat().st_size <= 0]
    if missing:
        raise FileNotFoundError("Final output verification failed:\n" + "\n".join(str(path) for path in missing))


def run_annual_pipeline(plan: AnnualPipelinePlan, logger: logging.Logger) -> None:
    clean_workdirs(plan.local_root)
    for spec in plan.years:
        logger.info("Annual workflow start: group=%s year=%s", plan.group, spec.year)
        clean_workdirs(plan.local_root)
        if plan.wait_for_source:
            wait_for_complete_source(spec.source_path, plan.wait_poll_seconds, logger)
        local_input = prepare_local_input(plan.local_root, spec.year, spec.source_path)
        config_path = build_year_config(plan, spec, local_input)
        run_cli(plan, config_path, "compute-indices", logger)
        run_cli(plan, config_path, "synthesize-critic", logger)
        target_dir = copy_outputs(plan, spec)
        verify_final_outputs(plan, spec)
        clean_workdirs(plan.local_root)
        logger.info("Annual workflow completed: group=%s year=%s output=%s", plan.group, spec.year, target_dir)
