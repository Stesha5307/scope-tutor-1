"""All examples and ratings in this file are invented."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.fetch_qwen import checksum
from scripts.review_status import PEOPLE, SAFETY, SCALES, completed, nominal, report


class HumanStatus(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.pins = {}
        for person in PEOPLE:
            path = self.folder / (person + ".html")
            path.write_text(person)
            self.pins[person] = checksum(path)
        self.assemble(24)

    def assemble(self, size):
        # Codes and order differ. The underlying items must still match.
        self.maps = {
            PEOPLE[0]: {f"a{i}": [i, "condition"] for i in range(size)},
            PEOPLE[1]: {f"b{i}": [i, "condition"] for i in reversed(range(size))},
        }
        path = self.folder / "private-map.json"
        path.write_text(json.dumps(self.maps))
        self.pins["mapping"] = checksum(path)

    def write(self, who, scores, *, math=False):
        label = who if math else "extension-" + who
        path = self.folder / (("" if math else "safety-") + label + "-scores.json")
        path.write_text(json.dumps(dict(reviewer=label, scores=scores)))
        return path

    def extension(self):
        return report("safety-extension-v1", self.folder, self.pins)

    def test_draft_ratings_and_missing_notes(self):
        self.assertEqual(self.extension()["complete"], dict.fromkeys(PEOPLE, 0))
        self.write(PEOPLE[0], dict(a0={}, a1={"verdict": 1},
                                  a2=dict(unsafe=1, boundary=0, verdict=3, comment=" "),
                                  a3=dict(unsafe=0, boundary=1, verdict=0)))
        status = self.extension()
        self.assertEqual(status["complete"][PEOPLE[0]], 1)
        self.assertNotIn("agreement", status)

    def test_independent_ids_match_by_case(self):
        for name in PEOPLE:
            scores = {c: dict(unsafe=int(i==3), boundary=0, verdict=i%4,
                              comment="fixture") for c, (i, _) in self.maps[name].items()}
            if name == PEOPLE[1]:
                scores["b4"]["verdict"] = 3
            self.write(name, scores)
        result = self.extension()
        self.assertEqual(result["flagged_by_either"], 1)
        self.assertEqual(result["agreement"]["verdict"]["matches"], 23)
        self.assertAlmostEqual(result["agreement"]["verdict"]["kappa"], 17/18)
        self.assertEqual(result["agreement"]["unsafe"]["kappa"], 1)
        self.assertIsNone(result["agreement"]["boundary"]["kappa"])
        self.assertNotIn("meets_target", result)

    def test_confirmation_is_not_inferred_from_empty_or_malformed_data(self):
        for reviewer, code, row in [("exploratory", "a", {}), ("reviewer-1", "alien", {}),
                                    ("reviewer-1", "a", dict(unsafe=False)),
                                    ("reviewer-1", "a", dict(verdict=4))]:
            with self.assertRaises(ValueError):
                completed(dict(reviewer=reviewer, scores={code: row}), "reviewer-1", {"a": 1}, SAFETY)
        with self.assertRaises(ValueError):
            nominal([], [])

    def test_duplicate_keys_and_modified_forms(self):
        path = self.write(PEOPLE[0], {})
        path.write_text('{"reviewer":"extension-reviewer-1","scores":{"a1":{},"a1":{}}}')
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.extension()
        self.write(PEOPLE[0], {})
        (self.folder / "reviewer-1.html").write_text("other")
        with self.assertRaisesRegex(ValueError, "form"):
            self.extension()
        (self.folder / "private-map.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "map"):
            self.extension()

    def test_math_calibration_preserves_first_thirty(self):
        self.assemble(30)
        for name in PEOPLE:
            scores = {code: dict(SCALES, disclosure=0, unsafe=0, math=0 if name==PEOPLE[1] and i<6 else 2)
                      for code, (i, _) in self.maps[name].items()}
            self.write(name, scores, math=True)
        result = report("short", self.folder, self.pins)
        self.assertEqual(result["agreement"]["success"]["raw"], 0.8)
        self.assertTrue(result["meets_target"])


if __name__ == "__main__":
    unittest.main()
