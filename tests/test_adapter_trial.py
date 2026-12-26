"""CPU-only trial checks. No real model, weights, training data or GPU."""

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import adapter_trial as cli
from tests.test_pilot_guard import Sensors, TURNS
from training import adapter_trial as trial
from training.pilot_guard import PilotStop, TARGET


class FixtureDriver:
    """Exercise the real guard and staging path with disposable sentinel bytes."""

    def __init__(self, factory, batches, directory):
        self.turns = batches
        self.path = directory / "adapter.safetensors"
        self.factory = factory
        self.steps = self.updates = 0
        self.losses = []
        self.verification = {}
        self.model = self.optimizer = self.pending = None
        self.saved = False

    def load(self):
        self.model = self.factory()
        self.optimizer = object()
        return 32, 655360, 904

    def accumulate(self, item):
        self.pending = object()
        self.steps += 1
        self.losses.append(0.5)
        return self.losses[-1], item.turn.teacher_tokens, True

    def update(self):
        self.pending = None
        self.updates += 1
        return self.updates, True, True

    def verify(self):
        self.path.write_bytes(b"fixture only")
        self.saved = True
        self.close()
        self.model = self.factory()
        return True, True, 0.0

    def close(self):
        self.model = self.optimizer = self.pending = None


class TrialExecution(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.dest = self.folder / "output"
        self.events = self.folder / "events.jsonl"
        self.sensors = Sensors()
        self.factory = Mock()
        self.report = {}

    def exercise(self):
        with patch.object(trial, "QwenDriver", FixtureDriver), self.events.open("xb") as log:
            trial.execute(TURNS, self.factory, self.sensors.guard, self.dest, log, self.report)

    def trace(self):
        return [json.loads(line) for line in self.events.read_bytes().splitlines()]

    def test_guarded_completion_and_native_file_names(self):
        self.exercise()
        self.assertEqual(self.factory.call_count, 2)
        self.assertTrue(self.report["released"])
        self.assertEqual((self.report["steps"], self.report["updates"]), (32, 4))
        self.assertGreater(self.report["teacher_tokens_per_s"], 0)
        self.assertEqual([r["steps"] for r in self.trace() if r["stage"] == "after_update"],
                         [8, 16, 24, 32])
        self.assertEqual(self.trace()[-2]["stage"], "before_reload")
        files = {f.name: trial.checksum(f) for f in self.dest.iterdir()}
        self.assertEqual(files, self.report["checkpoint"]["sha256"])
        self.assertEqual(set(files), {"adapters.safetensors", "adapter_config.json"})
        config = json.loads((self.dest / "adapter_config.json").read_bytes())
        self.assertEqual(config["num_layers"], 8)
        self.assertEqual(config["lora_parameters"]["rank"], 8)

    def test_pressure_blocks_before_model_and_keeps_readings(self):
        self.sensors.fields["available_estimate"] = TARGET - 1
        with self.assertRaisesRegex(PilotStop, "headroom"):
            self.exercise()
        self.factory.assert_not_called()
        self.assertEqual(len(self.trace()), 3)
        self.assertEqual(list(self.folder.iterdir()), [self.events])
        self.assertEqual(self.report["updates"], 0)

    def test_failure_after_checkpoint_write_discards_stage(self):
        self.factory.side_effect = [object(), RuntimeError("reload failed")]
        with self.assertRaisesRegex(RuntimeError, "reload failed"):
            self.exercise()
        self.assertEqual((self.report["steps"], self.report["updates"]), (32, 4))
        self.assertTrue(self.report["released"])
        self.assertEqual(list(self.folder.iterdir()), [self.events])

    def test_final_resource_stop_prevents_publication(self):
        def second_load():
            if self.factory.call_count == 2:
                self.sensors.fields["pressure_code"] = 4
            return object()
        self.factory.side_effect = second_load
        with self.assertRaisesRegex(PilotStop, "critical"):
            self.exercise()
        self.assertEqual(self.trace()[-1]["stage"], "after_verify")
        self.assertFalse(self.dest.exists())

    def test_existing_checkpoint_untouched(self):
        self.dest.mkdir()
        with self.assertRaisesRegex(PilotStop, "existing"):
            self.exercise()
        self.factory.assert_not_called()
        self.assertTrue(self.dest.exists())


class TrialBoundary(unittest.TestCase):
    def test_cpu_default_and_separate_gate(self):
        disabled = SimpleNamespace(read_text=lambda: "enable_updates = false")
        with patch.dict(os.environ), patch.object(cli, "CONFIG", disabled), \
                patch.object(cli, "verify_preview") as verify, \
                patch.object(cli, "snapshot") as gpu:
            with self.assertRaisesRegex(PilotStop, "disabled"):
                cli.run_once(run=True)
            verify.assert_not_called()
            gpu.assert_not_called()
        for flag in (False, "true", 1):
            with self.assertRaises(PilotStop):
                cli.validate_mode({"enable_updates": flag}, True)
        cli.validate_mode({"enable_updates": False}, False)
        with patch.dict(cli.STUDY, test_released=True), self.assertRaises(PilotStop):
            cli.validate_mode({"enable_updates": True}, True)

    def test_launch_path_on_disposable_cpu_fixtures(self):
        # Patch every machine boundary. Never alter the project config or load MLX.
        sensors = Sensors()
        config = SimpleNamespace(read_text=lambda: "enable_updates = true")
        mx = Mock()
        def snapshot():
            sys.modules["mlx"] = SimpleNamespace(core=mx)
            sys.modules["mlx.core"] = mx
            return {"device": "fixture"}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch.dict(sys.modules), \
                redirect_stdout(StringIO()), patch.object(cli, "CONFIG", config), \
                patch.object(cli, "ROOT", Path(tmp)), patch.object(cli, "OUT", Path(tmp) / "runs"), \
                patch.object(cli, "verify_preview", return_value={"training": {}}), \
                patch.object(cli, "metadata", return_value={}), \
                patch.object(cli, "verify_local_model", return_value=({}, {})), \
                patch.object(cli, "rebuild", return_value=TURNS), \
                patch.object(cli, "snapshot", side_effect=snapshot), \
                patch.object(cli, "Guard", return_value=sensors.guard), \
                patch.object(cli, "local_model", return_value=object()) as factory, \
                patch.object(trial, "QwenDriver", FixtureDriver):
            (Path(tmp) / "checkpoints").mkdir()
            mode = os.umask(0o077)
            try:
                cli.run_once(run=True)
            finally:
                os.umask(mode)
            path, = cli.OUT.glob("*/report.json")
            report = json.loads(path.read_bytes())
            self.assertEqual(report["status"], "verified_adapter")
            self.assertEqual(factory.call_count, 2)
            self.assertEqual(set(report["artifacts"]), {"inputs.json", "events.jsonl"})
            for file, sha in report["artifacts"].items():
                self.assertEqual(trial.checksum(path.parent / file), sha)
            output = Path(tmp) / "checkpoints" / report["checkpoint"]["name"]
            self.assertEqual(report["checkpoint"]["sha256"]["adapters.safetensors"],
                             trial.checksum(output / "adapters.safetensors"))

    def test_cpu_check_failure_has_private_report_and_no_mlx(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), redirect_stdout(StringIO()), \
                patch.object(cli, "OUT", Path(tmp)), patch.object(cli, "snapshot") as gpu, \
                patch.object(cli, "verify_preview", side_effect=PilotStop("bad receipt")):
            mode = os.umask(0o077)
            try:
                with self.assertRaisesRegex(PilotStop, "bad receipt"):
                    cli.run_once()
            finally:
                os.umask(mode)
            gpu.assert_not_called()
            path, = Path(tmp).glob("*/report.json")
            report = json.loads(path.read_bytes())
            self.assertEqual((report["status"], report["updates"]), ("stopped", 0))
            self.assertIsNone(report["checkpoint"])
            self.assertFalse(path.stat().st_mode & 0o077)

    def test_changed_file_state_or_untrusted_loader(self):
        load = Mock(return_value=(object(), {"quantization": cli.STUDY["model"]["quantization"]}))
        fake = SimpleNamespace(load_model=load)
        with patch.dict(sys.modules, {"mlx_lm.utils": fake}), patch.object(trial, "file_state") as state:
            state.return_value = {"new": 2}
            with self.assertRaises(PilotStop):
                trial.local_model({"old": 1})
            load.assert_not_called()
            trial.local_model({"new": 2})
            load.assert_called_once_with(trial.CONVERTED, lazy=False, strict=True, trust_remote_code=False)
            state.side_effect = [{"new": 2}, {"new": 3}]
            with self.assertRaisesRegex(PilotStop, "during load"):
                trial.local_model({"new": 2})

    def test_only_training_and_exact_mask_receipt(self):
        with patch.object(cli, "setup", return_value=(None, {})), \
                patch.object(cli, "load_development", return_value=[]) as read, \
                patch.object(cli.preview, "training_batches", return_value=((), {"ordered_digest": "x"})):
            with self.assertRaisesRegex(PilotStop, "teacher masks"):
                cli.rebuild({"ordered_digest": "y"})
            read.assert_called_once_with("train")

    def test_packed_tensor_shapes_and_dtypes(self):
        header = {}
        for name, shape in trial.shapes(False).items():
            if name.endswith(".lora_b"):
                rows = shape[1]
                prefix = name.removesuffix(".lora_b")
                for field in ("scales", "biases", "weight"):
                    packed = field == "weight"
                    header[prefix + "." + field] = dict(dtype="U32" if packed else "BF16",
                                                        shape=[rows, 320 if packed else 40])
        header.update({str(i): {"dtype": "BF16"} for i in range(904 - len(header))})
        index = dict.fromkeys(header, "model.safetensors")
        self.assertEqual(trial.inspect_layout(header, index)["trainable_values"], 655360)
        header[next(iter(header))]["dtype"] = "U32"
        with self.assertRaisesRegex(PilotStop, "projection"):
            trial.inspect_layout(header, index)
        index.pop("0")
        with self.assertRaisesRegex(PilotStop, "index"):
            trial.inspect_layout(header, index)
