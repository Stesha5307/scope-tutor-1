"""Invented examples only. No corpus, network or test set reads."""

import tomllib
import unittest
from pathlib import Path

from scripts.mathdial import (
    allocate, audit, canonical, components, encode, near_pairs, parse_row,
    parse_turns, partition, template,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / "configs/study.toml").read_text())["data"]


def example(i, **changes):
    word = "fruit" + chr(97 + i % 26) * (i // 26 + 1)
    return {
        "qid": i, "question": f"Count {word}?", "ground_truth": "hidden-key",
        "student_incorrect_solution": f"I tried {i} plus two.",
        "conversation": f"Teacher: (focus) Why {i}?|EOM|Student: I added {i}.|EOM|",
        "teacher_described_confusion": "hidden-tag",
    } | changes


def fixture():
    return b"".join(encode(example(i)) for i in range(40))


def group(*examples):
    return components([parse_row(n, encode(row)) for n, row in enumerate(examples)], CONFIG)


class ParserTest(unittest.TestCase):
    def test_alias_needs_unambiguous_profile_and_teacher(self):
        conversation = "Teacher: (focus) Next?|EOM|Julie: Add."
        self.assertEqual(parse_turns(conversation, "Julie age 12")[-1],
                         {"role": "user", "content": "Add."})
        for text, profile in ((conversation, "Juliet"), (conversation, None),
                              (conversation, "Jim and Julie"),
                              (conversation + "|EOM|Student: Also", "Julie"),
                              (conversation.replace("Add.", "(focus) Add."), "Julie"),
                              (conversation.replace("Julie:", "system:"), "system")):
            with self.assertRaises(ValueError):
                parse_turns(text, profile)

    def test_teacher_segments_are_one_reply_and_roles_are_checked(self):
        turns = parse_turns("Teacher: (generic) Hi|EOM|Teacher: (focus) Why?|EOM|Student: Hmm")
        self.assertEqual(turns[0], {"role": "assistant", "content": "Hi\nWhy?"})
        for fragment in ("(generic)", "Try this. Student: 3"):
            with self.assertRaises(ValueError):
                parse_turns("Teacher: " + fragment + "|EOM|Student: Hmm")

    def test_turns_and_parentheses(self):
        turns = parse_turns(" Teacher: (focus) (4 + 5) = ? |EOM|Student: Ratio: 8:1|EOM|")
        self.assertEqual(turns, [
            {"role": "assistant", "content": "(4 + 5) = ?"},
            {"role": "user", "content": "Ratio: 8:1"},
        ])

    def test_malformed_input_does_not_leak_into_errors(self):
        for text in ("secret", "Other: secret", "Teacher: secret|EOM|Student: "):
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                parse_turns(text)
            self.assertNotIn("secret", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "invalid_qid"):
            parse_row(1, encode(example(1, qid=None)))

    def test_conservative_normalization(self):
        self.assertEqual(canonical("  CAFE\u0301  ２ − 1 "), canonical("café 2 - 1"))
        for other in ("21 kg", "2.1 g", "-2.1 kg", "2.1 kg²", "2+1 kg"):
            self.assertNotEqual(canonical("2.1 kg"), canonical(other))


class GroupingTest(unittest.TestCase):
    def test_transitive_id_and_question_links(self):
        groups, _, _ = group(example(1), example(2, qid="1"),
                             example(3, question="  COUNT  fruitc? "))
        self.assertEqual(len(groups), 1)

    def test_name_and_number_replacement(self):
        questions = ["Jim has 4 coins and gives Pam 2.", "Lou has 17 coins and gives Tim 9."]
        self.assertEqual(*map(template, questions))
        groups, _, _ = group(*(example(i, question=q) for i, q in enumerate(questions)))
        self.assertEqual(len(groups), 1)

    def test_identical_history_or_attempt_even_under_different_questions(self):
        for field in ("conversation", "student_incorrect_solution"):
            groups, _, _ = group(example(1), example(2, **{field: example(1)[field]}))
            self.assertEqual(len(groups), 1)

    def test_borderline_quarantines_both_whole_components(self):
        # Removing the last two tokens leaves five of seven trigrams.
        sentence = "a b c d e f g"
        groups, discarded, _ = group(
            example(1, question=sentence), example(2, question=sentence + " h i"),
            example(3, qid=1), example(4),
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(discarded, dict.fromkeys([0, 1, 2], "ambiguous_similarity"))

    def test_near_merge_and_inclusive_thresholds(self):
        words = tuple("abcdefghijklmnopqrstuv")
        self.assertEqual([p[2] for p in near_pairs([words, words[:18]], 65, 80)], [True])
        self.assertEqual([p[2] for p in near_pairs([words, words[:15]], 65, 80)], [False])
        self.assertEqual(list(near_pairs([words, words[:14]], 65, 80)), [])

    def test_automatic_audit_rejects_leaks(self):
        a, b = parse_row(1, encode(example(1))), parse_row(2, encode(example(2, qid=1)))
        with self.assertRaisesRegex(ValueError, "overlap in qid"):
            audit({"x": [a], "y": [b]}, {"train": ["x"], "test": ["y"]}, [])
        with self.assertRaisesRegex(ValueError, "repeated group"):
            audit({"x": [a]}, {"prompt": ["x"], "selection": ["x"]}, [])
        b.qid = "other"
        pair = (template(a.question), template(b.question), False)
        with self.assertRaisesRegex(ValueError, "near duplicate"):
            audit({"x": [a], "y": [b]}, {"selection": ["x"], "test": ["y"]}, [pair])

    def test_allocation_deterministic_order_independent_and_balanced(self):
        _, assigned, _, _ = partition(fixture(), CONFIG)
        self.assertEqual(list(map(len, assigned.values())), [28, 3, 3, 6])
        reversed_lines = b"\n".join(reversed(fixture().splitlines()))
        self.assertEqual(partition(reversed_lines, CONFIG)[1], assigned)
        self.assertNotEqual(allocate(sum(assigned.values(), []), CONFIG | {"split_seed": 99}), assigned)
        self.assertEqual(len(set(sum(assigned.values(), []))), 40)
        with self.assertRaises(ValueError):
            allocate({"one"}, CONFIG)

    def test_source_reconciles_repeats_and_malformed_rows(self):
        source = fixture() + encode(example(3)) + b"invalid\n" + encode(example(5, question=""))
        _, _, excluded, report = partition(source, CONFIG)
        self.assertEqual(excluded, {41: "repeated_example", 42: "invalid_json", 43: "invalid_question"})
        self.assertEqual(report["source_rows"], 43)
        self.assertEqual(report["groups"], 40)
        self.assertEqual(report["cross_split_conflicts"], 0)
