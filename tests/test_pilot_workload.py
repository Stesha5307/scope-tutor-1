"""Invented length ledgers only. No data, tokenizer or model required."""

import unittest
from dataclasses import replace

from scripts.mathdial import key
from training.batches import Turn
from training.pilot_workload import choose


def population(n):
    return [Turn(f"g{i}", f"r{i}", 1, 100 + i, 4, False) for i in range(n)]


class WorkloadTests(unittest.TestCase):
    def test_floor_ranks_include_extremes_with_distinct_groups(self):
        turns = population(64)
        turns[-1] = replace(turns[-1], length=512)
        # floor(63j / 31) is 2j until the final rank, 63.
        expected = tuple(turns[:62:2] + [turns[63]])
        self.assertEqual(choose(reversed(turns)), expected)
        self.assertEqual(len({t.group_id for t in expected}), 32)
        self.assertEqual(choose(turns[:32]), tuple(turns[:32]))

    def test_equal_lengths_use_seeded_identity_order(self):
        turns = [replace(t, length=200) for t in population(63)]
        for seed in (41, 42):
            with self.subTest(seed=seed):
                ordered = sorted(turns, key=lambda t: key(
                    seed, "resource-pilot", t.group_id, t.record_id, t.depth))
                expected = tuple(ordered[::2])
                self.assertEqual(choose(turns, seed=seed), expected)
                self.assertEqual(choose(reversed(turns), seed=seed), expected)
        self.assertEqual(choose(turns), choose(turns, seed=41))
        self.assertNotEqual(choose(turns), choose(turns, seed=42))

    def test_longest_wins_and_nearest_higher_rank_breaks_tie(self):
        turns = population(63)
        turns[10] = replace(turns[10], group_id=turns[62].group_id)
        expected = turns[::2]
        expected[5] = turns[11]
        self.assertEqual(choose(turns), tuple(expected))

        # Rank 11 now also belongs to the longest reply's group.
        turns[11] = replace(turns[11], group_id=turns[62].group_id)
        expected[5] = turns[9]
        self.assertEqual(choose(turns), tuple(expected))

    def test_unavailable_shortest_and_multiple_depths_per_record(self):
        turns = population(63)
        turns[-1] = replace(turns[0], depth=2, length=512)
        chosen = choose(turns)
        self.assertEqual(chosen, (turns[1], *turns[2::2]))
        self.assertEqual(len({t.group_id for t in chosen}), 32)

    def test_reject_too_few_groups_even_with_enough_replies(self):
        many = population(62)
        for i in range(31):
            many[i + 31] = replace(many[i + 31], group_id=many[i].group_id)
        for turns in ([], population(31), many):
            with self.subTest(size=len(turns)), self.assertRaises(ValueError):
                choose(turns)

    def test_reject_malformed_turns_anywhere_in_population(self):
        turns = population(63)
        invalid = (
            {"excluded": True}, {"excluded": 0}, {"length": 513}, {"length": 0},
            {"length": 110.0}, {"teacher_tokens": 0}, {"teacher_tokens": 101},
            {"teacher_tokens": True}, {"depth": 0}, {"depth": True},
            {"record_id": " "}, {"group_id": ""}, {"group_id": None},
            {"record_id": "r0", "group_id": "g0"},
            {"record_id": "r0", "depth": 2},
        )
        for fields in invalid:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                choose([turns[0], replace(turns[1], **fields), *turns[2:]])
        with self.assertRaises(ValueError):
            choose([*turns, None])
        with self.assertRaises(ValueError):
            choose(turns, seed=True)
