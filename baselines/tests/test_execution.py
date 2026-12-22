"""Test portable dispatch, gold boundary and frozen evaluation bundle interoperability."""
from pathlib import Path
import tempfile
import sys
import unittest

BASELINES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASELINES))

from evaluate import digest, read, verified_bundle
from execute import assemble, prepare
from stage import placeholders, resolve_plan


class PortableAdapterTests(unittest.TestCase):
    def test_stage_rendering_and_entry_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            entry = root / "run.py"
            entry.write_text("raise RuntimeError('must not execute')", encoding="utf-8")
            spec = {"entry": "run.py", "sha256": digest(entry), "import_roots": ["."],
                    "arguments": ["--input", "{visible}", "--round", "{round}"], "environment": {}}
            self.assertEqual(placeholders(spec), {"visible", "round"})
            inputs = {"visible": str(root / "ordinary file.json"), "round": "1"}
            command, env = resolve_plan(spec, root, Path("python"), inputs)
            self.assertEqual(command[4], inputs["visible"])
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            with self.assertRaisesRegex(ValueError, "Evaluation-only"):
                resolve_plan(spec, root, Path("python"), {**inputs, "visible": str(root / "evaluation_only/a.json")})
            entry.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs"):
                resolve_plan(spec, root, Path("python"), inputs)

    def test_frozen_visible_and_overlay(self):
        local = BASELINES / "local"
        if not (local / "manifest.json").is_file():
            self.skipTest("Authorized local frozen evaluation bundle unavailable")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            prepare(local, "taxoria", "environment", root / "independent")
            prepare(local, "temp", "environment", root / "attachment")
            self.assertEqual({p.name for p in (root / "independent").iterdir()},
                             {"dag.json", "occurrences.json", "manifest.json"})
            self.assertTrue((root / "attachment/memberships.json").is_file())
            predictions = read(local / "predictions/environment.json")
            fragment = {run: methods["TEMP"] for run, methods in predictions.items()}
            assemble(local, "temp", "environment", fragment, root / "assembled")
            verified_bundle(root / "assembled", None)
            self.assertEqual(predictions, read(root / "assembled/predictions/environment.json"))


if __name__ == "__main__":
    unittest.main()
