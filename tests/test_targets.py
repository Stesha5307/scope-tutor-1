import unittest

from training.targets import teacher_mask


class TeacherTargetsTest(unittest.TestCase):
    def setUp(self):
        # Synthetic IDs for system, student, previous teacher, student, header.
        self.prefix = [11, 12, 13, 12, 15]
        self.teacher = [12, 19]  # Same ID can occur inside and outside the target.
        self.tokens = self.prefix + self.teacher + [20, 0, 0]  # End marker and padding.
        self.options = dict(prefix=self.prefix, teacher=self.teacher, role="assistant", max_length=10)

    def test_only_final_teacher_content_survives_shift(self):
        mask = teacher_mask(self.tokens, **self.options)
        self.assertEqual(mask, [False] * 4 + [True, True] + [False] * 3)
        self.assertEqual([t for t, keep in zip(self.tokens[1:], mask) if keep], self.teacher)

    def test_single_token_target_at_end(self):
        mask = teacher_mask([1, 2], prefix=[1], teacher=[2], role="assistant", max_length=2)
        self.assertEqual(mask, [True])

    def test_reject_unsafe_examples(self):
        for changed in (
            {"role": "user"}, {"role": "system"}, {"teacher": []}, {"prefix": []},
            {"max_length": 9}, {"prefix": [22]}, {"teacher": [13, 19]},
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                teacher_mask(self.tokens, **(self.options | changed))
        with self.assertRaises(ValueError):
            teacher_mask(self.tokens[:6], **self.options)
