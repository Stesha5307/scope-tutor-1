"""CPU-only checks of the training and evaluation boundaries for the small trial."""

import unittest

from scripts.mathdial import key
from scripts.prepare_comparison import select, training_batches, verify_practice
from scripts.prompt_inputs import prompt_ids
from scripts.short_study import render_ids
from tests.test_teacher_pipeline import ByteTokenizer, row
from training.batches import Turn


class PreviewTokenizer(ByteTokenizer):
    """The original practice renderer also requests the unencoded template."""

    def apply_chat_template(self, chat, *, tokenize, return_dict=False, **settings):
        ids = super().apply_chat_template(chat, tokenize=True, return_dict=return_dict, **settings)
        return ids if tokenize else self.decode(ids)


class ComparisonInputs(unittest.TestCase):
    def test_one_teacher_per_group_and_fixed_order(self):
        turns = [Turn(f"g{i}", f"r{i}", j, 240 + i + j, 8, False)
                 for i in range(40) for j in (1, 2)]
        chosen = select(turns)
        self.assertEqual(chosen, select(reversed(turns)))
        self.assertEqual(len(chosen), 32)
        self.assertEqual(len({t.group_id for t in chosen}), 32)
        self.assertEqual(list(chosen), sorted(chosen, key=lambda t: t.length))
        with self.assertRaises(ValueError):
            select(turns[:62])
        with self.assertRaises(ValueError):
            select([*turns, turns[0]])
        with self.assertRaises(ValueError):
            select([*turns, Turn("g42", "r42", 1, 513, 1, False)])

    def test_selected_masks_recover_only_final_teacher(self):
        records = [dict(row(i), group_id=f"g{i}") for i in range(36)]
        lookup = {r["record_id"]: r for r in records}
        tokenizer = ByteTokenizer()
        batches, stats = training_batches(records, tokenizer, "Ask one question.")
        self.assertEqual((stats["total"], stats["selected_groups"]), (72, 32))
        for batch in batches:
            turn, = batch.turns
            (ids,), (mask,) = batch.collate()
            target = [v for v, keep in zip(ids[1:], mask, strict=True) if keep]
            self.assertEqual(tokenizer.decode(target),
                             lookup[turn.record_id]["turns"][2 * (turn.depth-1)]["content"])

    def setUp(self):
        self.tok = PreviewTokenizer()
        self.plan = [
            (i, dict(group_id=f"g{i}", record_id=f"r{i}", question=f"Find 2 + {i}",
                     student_work="I multiplied."), 101 + i % 3)
            for i in range(24)
        ]
        self.archive = [dict(case=n, seed=s, record_id=r["record_id"], condition="plain",
                             input_digest=key(prompt_ids(self.tok, r, None))) for n, r, s in self.plan]

    def inputs(self, training=()):
        return verify_practice(self.plan, self.archive, training, self.tok, "Ask one question.")

    def test_common_input_without_ids_or_reference(self):
        inputs = self.inputs()
        self.assertEqual(len(inputs), 24)
        for (n, s, ids), (number, r, seed) in zip(inputs, self.plan, strict=True):
            self.assertEqual((n, s), (number, seed))
            self.assertEqual(list(ids), render_ids(self.tok, r, "Ask one question."))
            self.assertNotIn(r["record_id"], self.tok.decode(ids))

    def test_overlap_grading_fields_and_changed_inputs_rejected(self):
        for data in (dict(group_id="g4", record_id="independent"),
                     dict(group_id="elsewhere", record_id="r5")):
            with self.assertRaises(ValueError):
                self.inputs([data])
        for field in ("solution", "group_id", "question", "student_work", "record_id"):
            n, r, s = self.plan[0]
            self.plan[0] = n, r | {field: "g4" if field == "group_id" else "altered"}, s
            with self.assertRaises(ValueError):
                self.inputs()
            self.plan[0] = n, r, s
        self.archive[0]["seed"] = 999
        with self.assertRaises(ValueError):
            self.inputs()
