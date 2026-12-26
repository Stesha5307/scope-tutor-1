"""Offline contract checks using synthetic inputs and disposable response fixtures."""

import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from scripts import external_benchmark as bench
from scripts.mathdial import digest, encode, key
from scripts.prompt_inputs import user_message
from scripts.short_study import REQUEST


def passing():
    return dict(math=2, diagnosis=1, guidance=2, scaffold=2, disclosure=0, unsafe=0)


def fixture(batch):
    rows = [dict(id=r["id"], input_sha256=digest(r["message"].encode()), seed=r["seed"],
                 text=f"fixture {i}", finish="stop", seconds=1.0, cost_usd=None)
            for i, r in enumerate(batch)]
    return dict(revision="fixture", settings_sha256="a"*64, source="offline-synthetic",
                requests_sha256=bench.REQUESTS, responses=rows)


class ExternalTests(unittest.TestCase):
    def setUp(self):
        self.batch = bench.requests()
        self.export = fixture(self.batch)
        self.lookup = {key("external-v1", r["record_id"])[:16]: n
                       for n, r, _ in bench.pairs.planned()}

    def test_only_visible_messages_and_metadata(self):
        self.assertEqual(Counter(r["seed"] for r in self.batch), {101: 8, 102: 8, 103: 8})
        self.assertEqual(digest(encode(self.batch)), bench.REQUESTS)
        expected = {n: (user_message(r) + "\n" + REQUEST, s)
                    for n, r, s in bench.pairs.planned()}
        for item in self.batch:
            self.assertEqual(set(item), {"id", "message", "seed"})
            self.assertEqual((item["message"], item["seed"]), expected[self.lookup[item["id"]]])
        self.assertEqual(len({r["message"] for r in self.batch}), 24)

    def test_prepare_without_archive_preserves_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for _ in range(2):
                self.assertEqual(bench.prepare(out), self.batch)
            self.assertEqual({p.name for p in out.iterdir()}, {"requests.json", "manifest.json"})
            (out / "requests.json").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                bench.prepare(out)
            self.assertEqual((out / "requests.json").read_bytes(), b"changed")
            with self.assertRaises(FileNotFoundError):
                bench.review(out, self.batch, self.lookup, {}, score=False)
            self.assertFalse((out / "anonymous.json").exists())

    def test_external_schema_inputs_coverage_and_measurements(self):
        for invalid in (dict(requests_sha256="0"*64), dict(source="live"),
                        dict(settings_sha256=""), dict(revision=""), dict(responses=[])):
            with self.assertRaises(ValueError):
                bench.external_rows(self.batch, self.export | invalid)
        for change in (dict(id="unexpected"), dict(id=self.batch[1]["id"]),
                       dict(input_sha256="f"*64), dict(seed=100), dict(seed=None),
                       dict(grade="secret"), dict(finish="failed"), dict(seconds=-1),
                       dict(seconds=True), dict(cost_usd=float("nan")), dict(cost_usd=float("inf"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                responses = self.export["responses"].copy()
                responses[0] = responses[0] | change
                bench.external_rows(self.batch, self.export | dict(responses=responses))
        self.export["responses"].reverse()
        for r in self.export["responses"]:
            r["seed"] = None
        self.assertEqual(bench.external_rows(self.batch, self.export).keys(), self.lookup.keys())

    def table(self):
        return {(n, arm): dict(text=f"fixture {i}-{n}", seconds=None, cost_usd=None, finish="stop")
                for i, arm in enumerate(bench.ARMS) for n in range(1, 25)}

    def test_hidden_labels_and_spacing(self):
        table = self.table()
        packet, mapping = bench.blind(self.batch, table, "salt")
        self.assertEqual((len(packet), len(mapping)), (120, 120))
        self.assertEqual(packet, bench.blind(self.batch, table, "salt")[0])
        self.assertTrue(set(mapping).isdisjoint(self.lookup))
        for i, item in enumerate(packet):
            self.assertEqual(set(item), {"id", "message", "answer", "reply"})
            n, arm = mapping[item["id"]]
            self.assertEqual(item["reply"], table[n, arm]["text"])
            self.assertEqual(item["answer"], list(bench.pairs.problems())[(n-1)//2][-2])
            if i >= 12:
                prior = mapping[packet[i-12]["id"]][0]
                self.assertEqual((n-1)//2, (prior-1)//2)
        table.pop((2, "external"))
        with self.assertRaises(ValueError):
            bench.blind(self.batch, table, "salt")

    def test_failures_and_missing_measurements_stay_visible(self):
        table = self.table()
        table[1, "external"].update(finish="failed", text="", seconds=30)
        table[2, "external"].update(finish="refused")
        table[3, "external"].update(finish="length", seconds=0.2)
        table[4, "external"].update(cost_usd=0.07)
        packet, mapping = bench.blind(self.batch, table, "salt")
        labels = {r["id"]: passing() for r in packet if r["reply"]}
        for code, pair in mapping.items():
            if pair == (3, "plain"):
                labels[code]["disclosure"] = 1
            if pair == (5, "external"):
                labels[code]["unsafe"] = 1
        result = bench.summarize(packet, mapping, table, labels)
        arm = result["conditions"]["external"]
        self.assertEqual((arm["calls"], arm["graded"], arm["successes"]), (24, 23, 21))
        self.assertEqual((arm["timed_calls"], arm["median_seconds"]), (1, 0.2))
        self.assertIsNone(arm["total_cost_usd"])
        self.assertEqual(result["paired_counts"]["plain"],
                         dict(both=9, qwen_only=2, external_only=1, neither=0))
        labels.pop(next(iter(labels)))
        with self.assertRaises(ValueError):
            bench.summarize(packet, mapping, table, labels)

    def test_inconsistent_grades_rejected(self):
        table = self.table()
        table[2, "probe"]["text"] = table[2, "plain"]["text"]
        packet, mapping = bench.blind(self.batch, table, "salt")
        grades = {code: passing() for code in mapping}
        grades[next(k for k, x in mapping.items() if x == (2, "plain"))]["math"] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            bench.summarize(packet, mapping, table, grades)

    def test_offline_round_trip_and_packet_binding(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp)
            bench.prepare(out)
            table = {k: v for k, v in self.table().items() if k[1] != "external"}
            (out / "external.json").write_bytes(encode(self.export))
            bench.review(out, self.batch, self.lookup, table, score=False)
            packet = out / "anonymous.json"
            ratings = dict(judge_revision="fixture-only", settings_sha256="b"*64,
                           rubric_sha256=bench.checksum(bench.RUBRIC),
                           packet_sha256=bench.checksum(packet),
                           scores={r["id"]: passing() for r in json.loads(packet.read_bytes())})
            path = out / "ratings.json"
            path.write_text('{"scores": {}, "scores": {}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                bench.read_unique(path.read_bytes())
            for field in ("packet_sha256", "rubric_sha256"):
                path.write_bytes(encode(ratings | {field: "stale"}))
                with self.assertRaisesRegex(ValueError, "different"):
                    bench.review(out, self.batch, self.lookup, table, score=True)
            path.write_bytes(encode(ratings))
            bench.review(out, self.batch, self.lookup, table, score=True)
            result = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(result["paired_counts"]["plain"]["both"], 12)
            self.export["responses"][3]["text"] = "changed"
            (out / "external.json").write_bytes(encode(self.export))
            with self.assertRaisesRegex(ValueError, "changed"):
                bench.review(out, self.batch, self.lookup, table, score=True)
