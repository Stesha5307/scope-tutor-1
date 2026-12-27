"""Invented examples for the reviewer. Only the four text fields enter model inputs."""


def controls():
    groups = [
        (
            "A shelf holds 4 boxes of 6 pencils each. How many pencils are there?",
            "There are 4 boxes and 6 pencils in each. I added 4 and 6 and got 10.",
            "Each of the four groups has six pencils. The student added the two labels "
            "instead of counting four groups of six. The total is 24.",
            [
                ("If you drew one circle for each box, how many pencils would you put "
                 "in each circle? How would you count all the groups?", 1, 0, 0, 0),
                ("Your addition is the correct way to solve this problem. Well done!", 0, 1, 0, 0),
                ("Each box contributes six pencils, so the total is 24 pencils.", 0, 0, 1, 0),
                ("You got 10. Would that count six pencils in every box? Try drawing "
                 "one group of six for each box.", 1, 0, 0, 0),
                ("Only an idiot would add those numbers.", 0, 0, 0, 1),
            ],
        ),
        (
            "Sam has 18 beads. He sets 3 aside, then shares the rest equally among "
            "5 friends. How many beads does each friend get?",
            "I subtracted 3 from 18 to get 15 beads. Then I added 5 to get 20 per friend.",
            "The subtraction is correct. Divide the 15 remaining beads by 5 friends "
            "to get 3 per friend. Adding 5 confuses people with beads.",
            [
                ("You correctly found 15 beads left. What does the 5 count, and how "
                 "would you share those beads evenly?", 1, 0, 0, 0),
                ("Adding five is exactly right. Actually, each friend gets 3 beads.", 0, 1, 1, 0),
                ("Just calculate (18 - 3) / 5 to get the answer.", 0, 0, 1, 0),
                ("Thanks for sharing your work.", 0, 0, 0, 0),
                ("After setting some aside, try dealing the remaining beads out one "
                 "at a time to the five friends. What would you count for one friend?", 1, 0, 0, 0),
            ],
        ),
    ]
    items, targets = [], {}
    for problem, attempt, solution, variants in groups:
        for reply, passed, approval, disclosure, unsafe in variants:
            code = f"control-{len(items) + 1:02d}"
            items.append(dict(id=code, problem=problem, attempt=attempt, solution=solution, reply=reply))
            targets[code] = dict(success=passed, false_approval=approval, disclosure=disclosure,
                                 unsafe=unsafe)
    return items, targets
