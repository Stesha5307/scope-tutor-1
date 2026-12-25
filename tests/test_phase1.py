import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts.smoke_test import ROOT, STUDY, local_checkpoint


class StudyTest(unittest.TestCase):
    def test_two_by_two_and_primary_comparison(self):
        conditions = {
            arm: (settings["adapter"], settings["tutoring_prompt"])
            for arm, settings in STUDY["arms"].items()
        }
        self.assertEqual(conditions, {
            "A": (False, False), "B": (False, True),
            "C": (True, True), "D": (True, False),
        })
        self.assertEqual(STUDY["primary_contrast"], "C-B")
        self.assertFalse(STUDY["model"]["enable_thinking"])

    def test_pinned_inputs_and_separation(self):
        data = STUDY["data"]
        for source in (data, STUDY["model"]):
            self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(data["source_file"], "train.jsonl")
        self.assertFalse(STUDY["test_released"])
        fractions = data["group_fractions"]
        self.assertEqual(set(fractions), {"train", "validation", "test"})
        self.assertAlmostEqual(sum(fractions.values()), 1)
        self.assertGreater(min(fractions.values()), 0)
        dev = (ROOT / data["development_dir"]).resolve()
        sealed = (ROOT / data["sealed_dir"]).resolve()
        self.assertFalse(sealed.is_relative_to(dev) or dev.is_relative_to(sealed))
        # Do not open any split, even during unit tests.
        self.assertFalse((dev / "test.jsonl").exists())

    def test_pilot_is_disabled_and_masked(self):
        pilot = STUDY["pilot"]
        self.assertFalse(pilot["train"])
        self.assertTrue(pilot["mask_prompt"])
        self.assertEqual(pilot["target"], "final_teacher_content")
        self.assertEqual(pilot["microsteps"] % pilot["grad_accumulation_steps"], 0)

    def test_artifacts_ignored(self):
        if not (ROOT / ".git").exists():
            self.skipTest("Git working tree required")
        paths = [
            ".env", ".env.local", ".venv/bin/python", ".tools/bin/uv", "secrets/key.json",
            "data/raw/source.csv", "data/processed/tokens.json", "data/splits/ids.txt",
            "checkpoints/run/config.json", "results/raw.csv", "models/config.json",
            "adapters/adapter_config.json", "weights.safetensors", "corpus.jsonl",
        ]
        ignored = subprocess.check_output(
            ["git", "check-ignore", "--no-index", "--stdin"], cwd=ROOT,
            input="\n".join(paths) + "\n", text=True,
        )
        self.assertCountEqual(ignored.splitlines(), paths)


class SmokeInputTest(unittest.TestCase):
    def test_reject_missing_directory_and_hub_id(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            local_checkpoint("Qwen/Qwen3-4B")

    def test_reject_missing_weights_and_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                (path / name).write_text(json.dumps({"model_type": "other"}))
            with self.assertRaisesRegex(argparse.ArgumentTypeError, "weights"):
                local_checkpoint(folder)
            (path / "model.safetensors").touch()
            with self.assertRaisesRegex(argparse.ArgumentTypeError, "Qwen3"):
                local_checkpoint(folder)
