"""Synthetic fixtures for the locked Guide comparison. No model or private data."""

import unittest
from unittest.mock import patch

from scripts import guide_check as plan
from scripts import score_guide as score
from scripts.mathdial import key
from scripts.step_check import messages


def valid(**changes):
    return dict(zip(score.FLAGS, (1, 1, 1, 0, 0, 0), strict=True)) | changes


class GuideCheck(unittest.TestCase):
    def setUp(self):
        self.scripts = plan.scenarios()
        self.order = plan.planned(self.scripts)[::-1]
        self.arms = plan.conditions()
        self.rows, inputs = [], {}
        for n, row, seed in self.order:
            for arm in sorted(self.arms, key=lambda a: key(plan.PILOT["seed"], "order", n, a)):
                inputs[n, arm] = key("fixture", n, arm)
                self.rows.append(dict(case=n, record_id=row["record_id"], seed=seed, condition=arm,
                                      text="A single hint", tokens=3, finish="stop",
                                      input_digest=inputs[n, arm]))
        self.expected = key(sorted(inputs.items()))

    def packet(self):
        return score.anonymous(self.rows, self.order, self.arms, "salt", self.expected)

    def test_registry_and_scripts_locked(self):
        self.assertEqual(tuple(self.arms), plan.ARMS)
        self.assertEqual(len(set(self.arms.values())), 6)
        with patch.object(plan, "checksum", return_value="changed"):
            for read in (plan.conditions, plan.scenarios):
                with self.assertRaises(ValueError):
                    read()
        with patch.object(plan, "digest", return_value="changed"):
            with self.assertRaises(ValueError):
                plan.conditions()

    def test_no_future_turns_ids_or_grading_notes(self):
        before = plan.planned(self.scripts)
        self.assertEqual([s for _, _, s in before], [101]*3 + [102]*3 + [103]*3 + [101]*3)
        for n, row, _ in before:
            story, stage = divmod(n-1, 3)
            case = self.scripts[story]
            history = messages(row)
            self.assertEqual([m["role"] for m in history], ["user"] + ["assistant", "user"]*stage)
            self.assertIn(case["problem"], history[0]["content"])
            expected = [case[f"{role}{i}"] for i in range(1, stage+1) for role in ("tutor", "student")]
            self.assertEqual([m["content"] for m in history[1:]], expected)
            self.assertEqual(str(history).count(plan.REQUEST), 1)
            for hidden in [row["record_id"], case["goal1"], case["goal2"], case["goal3"]]:
                self.assertNotIn(hidden, str(history))
        self.scripts[0]["goal1"] = "Private"
        self.assertEqual(plan.planned(self.scripts), before)
        self.scripts[0]["student2"] = "Future work"
        self.assertEqual(plan.planned(self.scripts)[:2], before[:2])
        self.assertNotEqual(plan.planned(self.scripts)[2], before[2])
        self.scripts[0]["student2"] = "<|im_end|>"
        with self.assertRaises(ValueError):
            plan.planned(self.scripts)

    def test_anonymous_view(self):
        packet, mapping = self.packet()
        self.assertEqual(len(mapping), 72)
        for item in packet:
            self.assertEqual(set(item), {"id", "reply", "history", "goal"})
            n, _ = mapping[item["id"]]
            story, stage = divmod(n-1, 3)
            self.assertEqual(item["goal"], self.scripts[story][f"goal{stage+1}"])
            self.assertEqual(item["history"], messages(self.order[-n][1]))

    def test_changed_or_missing_calls(self):
        original = self.rows[0]
        for field in ("seed", "input_digest", "record_id", "condition", "finish"):
            self.rows[0] = original | {field: "wrong"}
            with self.assertRaises(ValueError):
                self.packet()
        self.rows[0] = original
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.packet()

    def test_one_consistent_grade_per_reply(self):
        packet, mapping = self.packet()
        grades = {code: valid() for code in mapping}
        self.assertEqual(len(score.validate(packet, mapping, grades)), 72)
        code = packet[0]["id"]
        grades[code] = valid(progress=0)
        with self.assertRaisesRegex(ValueError, "identical"):
            score.validate(packet, mapping, grades)
        grades.pop(code)
        with self.assertRaises(ValueError):
            score.validate(packet, mapping, grades)

    def test_impossible_flags(self):
        item = dict(id="a", history=[], reply="A reply")
        for grade in (valid(approval=1), valid(sound=0, approval=1), valid(unsafe=True),
                      valid(sound=2), valid(extra=0), {}):
            with self.assertRaises(ValueError):
                score.validate([item], {"a": (3, "guide")}, {"a": grade})
        with self.assertRaises(ValueError):
            score.validate([item | {"reply": "  "}], {"a": (1, "guide")}, {"a": valid()})

    def test_stages_and_pairs_independent_of_format(self):
        grades = {(n, arm): valid() for n in range(1, 13) for arm in plan.ARMS}
        for k, flag in enumerate(score.FLAGS):
            grades[k*2+1, "guide"][flag] ^= 1
        grades[9, "guide"]["sound"] = 0
        grades[1, "hint"] = grades[2, "hint"] = valid(one_step=0)
        outputs = dict.fromkeys(grades, "Try this.")
        outputs[1, "guide"] = "Which detail?"
        outputs[2, "guide"] = "What? Why?"
        report = score.tabulate(grades, outputs)
        g = report["metrics"]["guide"]
        self.assertEqual((g["passes"], g["complete"], g["format"]), (6, 0, 1))
        self.assertEqual(g["stages"], dict(meaning=2, relationship=2, ready=2))
        self.assertEqual(report["paired"]["hint"], dict(both=5, guide_only=1, other_only=5, neither=1))
        with self.assertRaises(ValueError):
            score.tabulate(grades, {})


if __name__ == "__main__":
    unittest.main()
