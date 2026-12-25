"""Reversible fixture checks with invented IDs, no MLX or model files."""

import re
import unittest
from collections import Counter
from unittest.mock import patch

from scripts.audit_targets import REQUEST
from scripts.pilot_fixtures import _attempt, tiny_batches
from scripts.step_check import conditions
from tests.test_teacher_pipeline import ByteTokenizer
from training.examples import render, teacher_chats


class WordTokenizer(ByteTokenizer):
    """Use large source IDs to make omissions from compact remapping detectable."""

    pad_token_id = 100_000

    def __init__(self):
        self.lexicon = {}
        self.inverse = {}

    def encode(self, text, add_special_tokens):
        pieces = re.findall(r"\s+|\w+|[^\w\s]", text)
        for token in pieces:
            code = self.lexicon.setdefault(token, 1000 + len(self.lexicon))
            self.inverse[code] = token
        return [self.lexicon[token] for token in pieces]

    def decode(self, ids, **kwargs):
        return "".join(self.inverse[i] for i in ids)

    def apply_chat_template(self, *args, **kwargs):
        text = bytes(super().apply_chat_template(*args, **kwargs)).decode()
        return self.encode(text, add_special_tokens=False)


class FixtureTests(unittest.TestCase):
    def test_single_target_per_unique_problem_in_length_order(self):
        batches = tiny_batches(WordTokenizer())
        self.assertEqual(batches, tiny_batches(WordTokenizer()))
        self.assertEqual(len(batches), 32)
        turns = [t for b in batches for t in b.turns]
        self.assertTrue(all(len(b.turns) == 1 for b in batches))
        self.assertEqual(len({t.group_id for t in turns}), 32)
        self.assertEqual(len({t.record_id for t in turns}), 32)
        self.assertEqual(len({_attempt(i)["question"] for i in range(32)}), 32)
        self.assertEqual(Counter(t.depth for t in turns), {1: 16, 2: 8, 3: 8})
        lengths = [t.length for t in turns]
        self.assertEqual(lengths, sorted(lengths))
        self.assertLess(lengths[0], lengths[-1])
        self.assertLessEqual(lengths[-1], 512)
        self.assertTrue(all(not t.excluded for t in turns))

    def test_teacher_spans_and_global_id_table_round_trip(self):
        tokenizer = WordTokenizer()
        batches = tiny_batches(tokenizer)
        table = {}
        rows = {_attempt(i)["record_id"]: _attempt(i) for i in range(32)}
        for batch in batches:
            turn, = batch.turns
            row = rows[turn.record_id]
            chat = list(teacher_chats(row, conditions()["connect"], REQUEST))[-1][1]
            source = render(tokenizer, chat)
            (ids,), (mask,) = batch.collate()
            self.assertEqual(len(ids), turn.length)
            self.assertNotIn(batch._pad_id, ids)
            for compact, original in zip(ids, source.tokens, strict=True):
                self.assertEqual(table.setdefault(compact, original), original)
            positions = [i + 1 for i, keep in enumerate(mask) if keep]
            self.assertEqual(len(positions), turn.teacher_tokens)
            start = len(source.prefix)
            self.assertEqual(positions, list(range(start, start + len(source.teacher))))
            self.assertEqual(tokenizer.decode([table[ids[i]] for i in positions]),
                             row["turns"][-1]["content"])
        self.assertEqual(len({b._pad_id for b in batches}), 1)
        table[batches[0]._pad_id] = tokenizer.pad_token_id
        self.assertEqual(len(set(table.values())), len(table))
        self.assertEqual(set(table), set(range(len(table))))
        self.assertLessEqual(len(table), 512)

    def test_overlong_input_or_too_many_token_types_fail(self):
        with self.assertRaisesRegex(ValueError, "length"):
            tiny_batches(ByteTokenizer())
        with patch("scripts.pilot_fixtures.VOCAB_SIZE", 5):
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                tiny_batches(WordTokenizer())
