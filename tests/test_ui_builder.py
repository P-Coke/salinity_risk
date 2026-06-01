from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from salinity_risk.config import PipelineConfig
from salinity_risk_ui.builder import build_cli_commands, build_pipeline_config
from salinity_risk_ui.presets import center_sample_preset, default_preset


class UiBuilderTests(unittest.TestCase):
    def test_default_preset_builds_pipeline_config(self) -> None:
        state = default_preset()
        payload = build_pipeline_config(state)
        self.assertEqual(payload["band_mapping"]["1"], "B")
        self.assertEqual(payload["normalized_cache_backend"], "uint16_tif")
        self.assertEqual(payload["summary_names"]["B3"], "CVEG")

    def test_center_sample_preset_builds_group_commands(self) -> None:
        state = center_sample_preset()
        state.group_selection = "B2"
        commands = build_cli_commands(state)
        self.assertEqual(len(commands), 4)
        self.assertIn("compute-indices --group B2", commands[0])
        self.assertIn("synthesize-critic --group B2", commands[1])
        self.assertIn("export-cache --group B2 --kind normalized", commands[2])

    def test_directory_input_collection_resolves_tiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "a.tif").write_bytes(b"")
            (root / "b.tif").write_bytes(b"")
            config = PipelineConfig(
                input_path=root,
                formula_config_path=Path("config/formulas.json"),
                input_collection_mode="directory",
            )
            paths = config.resolve_input_paths()
            self.assertEqual([path.name for path in paths], ["a.tif", "b.tif"])

    def test_manifest_input_collection_resolves_tiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tile1 = root / "tile_1.tif"
            tile2 = root / "tile_2.tif"
            tile1.write_bytes(b"")
            tile2.write_bytes(b"")
            manifest = root / "tiles.txt"
            manifest.write_text(f"# tiles\n{tile1}\n\n{tile2}\n", encoding="utf-8")
            config = PipelineConfig(
                input_path=root,
                formula_config_path=Path("config/formulas.json"),
                input_collection_mode="manifest",
                input_manifest_path=manifest,
            )
            paths = config.resolve_input_paths()
            self.assertEqual(paths, (tile1, tile2))


if __name__ == "__main__":
    unittest.main()
