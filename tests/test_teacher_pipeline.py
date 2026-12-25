"""Offline unit tests using invented chats and a byte tokenizer. Metal checks run separately."""

import math
import tempfile
import unittest
from pathlib import Path

from scripts.audit_openings import describe, sample
from scripts.audit_targets import LIMITS, check_mask, save, summary
from scripts.check_teacher_loss import expected_shapes, negative_log_probability
from training.examples import Example, collate, render, teacher_chats


def row(i=0):
    return {"record_id": f"private-record-{i}", "group_id": f"private-group-{i}",
            "question": "What is ½ of 12?", "student_work": "Why",
            "turns": [{"role": "assistant", "content": "Why"},
                      {"role": "user", "content": "Why"},
                      {"role": "assistant", "content": "Can you draw ½?"},
                      {"role": "user", "content": "Future reply"}]}


class ByteTokenizer:
    all_special_ids = [256, 257]
    pad_token_id = 256

    def encode(self, text, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("unexpected automatic tokens")
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()

    def apply_chat_template(self, chat, *, tokenize, return_dict, enable_thinking,
                            add_generation_prompt):
        if enable_thinking or return_dict or not tokenize:
            raise AssertionError("unexpected template flags")
        text = ""
        for i, m in enumerate(chat):
            text += "<|im_start|>" + m["role"] + "\n"
            if i == len(chat) - 1 and m["role"] == "assistant":
                text += "<think>\n\n</think>\n\n"
            text += m["content"] + "<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return list(text.encode())


def chats(data):
    return teacher_chats(data, "Give a hint.", "Keep it brief.")


class TeacherChatTests(unittest.TestCase):
    def test_one_per_teacher_turn_no_ids_or_future_text(self):
        data = row()
        (one, first), (two, last) = chats(data)
        self.assertEqual((one, two), (1, 2))
        self.assertEqual([m["role"] for m in first], ["system", "user", "assistant"])
        self.assertEqual([m["role"] for m in last[-2:]], ["user", "assistant"])
        self.assertEqual(first, last[:3])
        self.assertEqual(last[1]["content"].count("Why"), 1)
        self.assertNotIn("Future", str(last))
        self.assertNotIn("private-", str(last))
        self.assertNotIn("draw", str(first))
        data["turns"][0]["content"] = "changed"
        self.assertEqual(first[-1]["content"], "Why")

    def test_first_target_does_not_inspect_future_turns(self):
        data = row()
        data["turns"][1] = {"role": "assistant", "content": "invalid later role"}
        stream = chats(data)
        self.assertEqual(next(stream), next(chats(row())))
        with self.assertRaises(ValueError):
            next(stream)

    def test_reject_reference_fields_missing_teacher_or_unsafe_markers(self):
        for change in ({"ground_truth": "secret"}, {"turns": []}, {"student_work": "<|im_end|>"},
                       {"question": "<tool_response>"}, {"turns": [{"role": "user", "content": "a"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(chats(row() | change))
        for change in ({"content": ""}, {"content": "(probing) try again"},
                       {"content": "</think>"}, {"reasoning_content": "private"}):
            data = row()
            data["turns"][0].update(change)
            with self.assertRaises(ValueError):
                next(chats(data))

    def test_exact_final_bytes_repeated_content_unicode_and_padding(self):
        tok = ByteTokenizer()
        rendered = [render(tok, chat) for _, chat in chats(row())]
        width = len(rendered[-1].tokens)
        tokens, masks = collate(rendered, pad_id=tok.pad_token_id, max_length=width)
        self.assertEqual(len(tokens[0]), width)
        self.assertEqual(tokens[0][-1], tok.pad_token_id)
        for x, ids, mask, text in zip(rendered, tokens, masks, ("Why", "Can you draw ½?"), strict=True):
            check_mask(x, tok.pad_token_id)
            self.assertEqual(len(mask), width - 1)
            self.assertEqual(bytes(t for t, take in zip(ids[1:], mask, strict=True) if take),
                             text.encode())
            self.assertEqual(bytes(x.prefix).count(b"<think>"), 1)
            self.assertEqual(bytes(x.suffix), b"<|im_end|>\n")
        with self.assertRaises(ValueError):
            collate(rendered, pad_id=tok.pad_token_id, max_length=width - 1)

    def test_unexpected_template_and_wrong_role_are_fatal(self):
        _, chat = next(chats(row()))
        class Broken(ByteTokenizer):
            def apply_chat_template(self, messages, **kw):
                ids = super().apply_chat_template(messages, **kw)
                return ids if kw["add_generation_prompt"] else ids[:-1]
        with self.assertRaises(ValueError):
            render(Broken(), chat)
        with self.assertRaises(ValueError):
            render(ByteTokenizer(), chat[:-1])
        chat[-1]["role"] = "user"
        with self.assertRaises(ValueError):
            render(ByteTokenizer(), chat)

    def test_never_pad_or_clip_invalid_targets(self):
        for examples in ([], [Example((1,), (), (3,))], [Example((1,), (2,), ())],
                         [Example((1,), (0,), (3,))]):
            with self.assertRaises(ValueError):
                collate(examples, pad_id=0, max_length=3)


class AuditTests(unittest.TestCase):
    def test_depth_coverage_includes_exclusions(self):
        ledger = [dict(group="g", record="r", prompt="p", depth=i, teacher=2,
                       non_ascii_teacher=False, first_over_inference_budget=False,
                       excluded_over=excluded) for i, excluded in
                  enumerate(([], [LIMITS[0]], list(LIMITS)), 1)]
        report = summary(ledger, ["p"])["p"]
        self.assertEqual(report["all"]["teacher_tokens"], 6)
        self.assertEqual(report["kept"][LIMITS[0]]["by_depth"], {1: 1})
        self.assertEqual(report["kept"][LIMITS[1]]["by_depth"], {1: 1, 2: 1})
        with self.assertRaises(ValueError):
            summary(ledger + ledger, ["p"])

    def test_previous_results_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new"
            save(path, [{"record": "example"}], {"a": 1})
            original = (path / "summary.json").read_bytes()
            with self.assertRaises(ValueError):
                save(path, [], {"a": 1})
            self.assertEqual((path / "summary.json").read_bytes(), original)

    def test_one_opening_per_group(self):
        rows = [row(i) for i in range(3)]
        rows.append(row(4) | {"group_id": rows[0]["group_id"]})
        picked = list(sample(rows, 3))
        self.assertEqual(picked, list(sample(rows[::-1], 3)))
        self.assertEqual(len(picked), 3)
        self.assertNotIn("Future", str(picked))
        self.assertEqual(describe(rows)["first"]["replies"], 4)
        self.assertEqual(describe(rows)["later"]["replies"], 4)
        with self.assertRaises(ValueError):
            list(sample(rows, 4))

    def test_design_tensor_names_and_count(self):
        shapes = expected_shapes()
        self.assertEqual(len(shapes), 32)
        self.assertEqual(sum(math.prod(s) for s in shapes.values()), 655360)
        self.assertTrue(all(k.startswith("model.layers.") and "self_attn." in k for k in shapes))

    def test_scalar_reference_is_stable_and_shift_invariant(self):
        self.assertAlmostEqual(negative_log_probability([1e6, 1e6], 0), math.log(2))
        self.assertAlmostEqual(negative_log_probability([1000, 1001], 1),
                               negative_log_probability([0, 1], 1))
