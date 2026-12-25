import unittest

from training.opening_flags import opening_flags


class OpeningFlagsTest(unittest.TestCase):
    def test_address_needs_a_name_missing_from_both_inputs(self):
        self.assertEqual(opening_flags("A sample", "", "Hi Sam, how many bins?"), {"name"})
        self.assertEqual(opening_flags("", "", "Hello George. Check the units."), {"name"})
        self.assertEqual(opening_flags("SAM's bins", "", "Hi Sam!"), set())
        self.assertEqual(opening_flags("", "I counted (george).", "Hi, George."), set())

    def test_skip_uncertain_names(self):
        for text in (
            "Hi Can, you help?", "Hello There!", "Dear student,", "Dear Student,",
            "Hi Can you count?", "Hey you!", "Sam has three bins.", "Hi Two Bins!",
        ):
            with self.subTest(text=text):
                self.assertEqual(opening_flags("", "", text), set())

    def test_flags_can_overlap(self):
        text = "  Hello,\tÉva !\nCould you please walk  me through your solution?  "
        self.assertEqual(opening_flags("", "", text), {"name", "general"})
        self.assertEqual(opening_flags("", "éva", text), {"general"})

    def test_generic_requests(self):
        for text in (
            "Walk me through the answer.", "Can you talk me through your work ?",
            "Hello! Guide me through your solution, please.", "EXPLAIN YOUR SOLUTION",
            "Please explain your answer to this problem.",
        ):
            with self.subTest(text=text):
                self.assertEqual(opening_flags("", "", text), {"general"})

    def test_specific_or_mixed_requests(self):
        for text in (
            "Walk me through the first step.", "Explain your answer of 27.",
            "Could you guide me through your work on the bins?",
            "Count the bins. Can you explain your solution?",
            "Explain your solution. Why divide by three?", "",
        ):
            with self.subTest(text=text):
                self.assertEqual(opening_flags("", "", text), set())
