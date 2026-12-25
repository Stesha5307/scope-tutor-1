"""Invented dialogues only. No dataset, model, MLX or optimizer required."""

import unittest
from unittest.mock import patch

from tests.test_teacher_pipeline import ByteTokenizer, row
from training.batches import iter_batches
from training.examples import render, teacher_chats


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.ledger = []
        self.tok = ByteTokenizer()
        self.options = dict(system="Give a hint.", request="Keep it brief.",
                            batch_size=3, max_length=1024, audit=self.ledger.append)

    def batches(self, records, **changes):
        return iter_batches(records, self.tok, **(self.options | changes))

    def test_order_and_partial_batch(self):
        records = [row(9), row(3)]
        batches = list(self.batches(iter(records)))
        self.assertEqual([len(b.turns) for b in batches], [3, 1])
        self.assertEqual([t for b in batches for t in b.turns], self.ledger)
        self.assertEqual([(t.group_id, t.record_id, t.depth) for t in self.ledger],
                         [(r["group_id"], r["record_id"], i) for r in records for i in (1, 2)])
        self.assertEqual(batches, list(self.batches(records, audit=lambda t: None)))
        for batch in batches:
            rows, masks = batch.collate()
            for turn, ids, mask in zip(batch.turns, rows, masks, strict=True):
                self.assertEqual(sum(mask), turn.teacher_tokens)
                self.assertEqual(len(ids) - ids.count(self.tok.pad_token_id), turn.length)
                supervised = bytes(t for t, keep in zip(ids[1:], mask, strict=True) if keep)
                self.assertEqual(supervised.decode(), row()["turns"][2 * (turn.depth - 1)]["content"])
                self.assertNotIn(b"private-", bytes(ids[:turn.length]))

    def test_only_examples_reach_array_builder(self):
        batch = next(self.batches([row()]))
        with patch("training.batches.batch_arrays") as arrays:
            self.assertIs(batch.arrays(), arrays.return_value)
            expected = tuple(render(self.tok, chat) for _, chat in
                             teacher_chats(row(), self.options["system"], self.options["request"]))
            arrays.assert_called_once_with(expected, pad_id=self.tok.pad_token_id, max_length=1024)

    def test_yield_before_reading_later_turns_or_records(self):
        data = row()
        data["turns"][1]["role"] = "assistant"

        def source():
            yield data
            self.fail("unexpected read ahead")

        stream = self.batches(source(), batch_size=1)
        self.assertEqual(self.ledger, [])
        self.assertEqual(next(stream).turns[0].depth, 1)
        self.assertEqual(len(self.ledger), 1)
        with self.assertRaises(ValueError):
            next(stream)

    def test_accept_exact_limit_skip_whole_overlong_turns(self):
        first, _ = next(self.batches([row()], audit=lambda t: None)).turns
        batch, = self.batches([row(1), row(2)], max_length=first.length, batch_size=2)
        self.assertEqual([t.excluded for t in self.ledger], [False, True, False, True])
        self.assertEqual(batch.turns, (self.ledger[0], self.ledger[2]))
        self.assertEqual([sum(mask) for mask in batch.collate()[1]], [3, 3])
        self.ledger.clear()
        self.assertEqual(list(self.batches([row()], max_length=first.length - 1)), [])
        self.assertEqual([t.depth for t in self.ledger if t.excluded], [1, 2])

    def test_invalid_settings_and_nontraining_rows_fail(self):
        for options in (dict(batch_size=0), dict(batch_size=True), dict(max_length=-1),
                        dict(system=""), dict(request=""), dict(audit=None)):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                list(self.batches([row()], **options))
        for data in (row() | {"ground_truth": "secret"},
                     {k: v for k, v in row().items() if k != "turns"}):
            with self.assertRaises(ValueError):
                list(self.batches([data]))
        self.assertEqual(self.ledger, [])
