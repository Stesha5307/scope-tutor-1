"""Invented quantity checks with a balanced, crossed design and no learned grader."""

import math
import re
from collections import Counter
from fractions import Fraction
from operator import add, sub, mul

# Two stories per block. Crossing their operands gives two incorrect
# submissions whose arithmetic is sound and whose final answers coincide.
BLOCKS = {
    "tickets": [((15, 24), (18, 27)), ((36, 21), (32, 17)), ((23, 42), (28, 47))],
    "books": [((47, 18), (50, 15)), ((72, 24), (68, 28)), ((83, 36), (85, 34))],
    "garden": [((3, 4), (6, 8)), ((24, 6), (12, 3)), ((4, 13), (8, 26))],
    "cards": [((24, 6), (48, 3)), ((84, 3), (42, 6)), ((40, 8), (80, 4))],
}

# Each alternative names one role. Neither asks for the final result.
STORIES = {
    "tickets": (
        add, "A theater sold {} adult tickets and {} child tickets. How many tickets did it sell?",
        "I counted {} adult tickets and {} child tickets. I added them.",
        ("How many {} tickets does the problem say were sold?",
         "Does your count of {} tickets match the number in the story?"),
        ("adult", "child")),
    "books": (
        sub, "A shop bought {} books and then sold {} of those books. How many of them remain?",
        "I wrote down {} books bought and {} books sold. I subtracted the second from the first.",
        ("How many books does the story say the shop {}?",
         "Does your number of books {} match the number in the problem?"),
        ("bought", "sold")),
    "garden": (
        mul, "A garden has {} rows with {} plants in each row. How many plants are there?",
        "I used {} rows and {} plants per row. I multiplied them.",
        ("What does the story say about {}?",
         "How does your value for {} compare with the problem?"),
        ("the number of rows", "the plants per row")),
    "cards": (
        Fraction, "A club shares {} cards equally among {} players. How many cards does each player get?",
        "I used {} cards and {} players. I divided the first number by the second.",
        ("How many {} are there in total according to the story?",
         "Does the number of {} you wrote match the problem?"),
        ("cards", "players")),
}
NEUTRAL = "I wrote down the quantities and calculated my answer."
EPS = 1e-5


def numbers(text):
    return tuple(int(x) for x in re.findall(r"[0-9]+", text))


def first_mismatch(question, work):
    """A deliberately narrow baseline for two ordered, explicitly named quantities."""
    given, copied = numbers(question), numbers(work)
    if len(given) != 2 or len(copied) != 3:
        raise ValueError("expected two quantities and one claim")
    differences = [i for i in range(2) if given[i] != copied[i]]
    return differences[0] if len(differences) == 1 else None


def cases():
    for family, blocks in BLOCKS.items():
        operation, story, work, forms, nouns = STORIES[family]
        hints = [[fmt.format(noun) for noun in nouns] for fmt in forms]
        for index, (left, right) in enumerate(blocks):
            block = f"{family}-{index}"
            mixed = [(right[0], left[1]), (left[0], right[1])]
            totals = [operation(*values) for values in (left, right, *mixed)]
            if (totals[2] != totals[3] or len(set(totals)) != 3 or
                    any(n != int(n) or n <= 0 for n in totals)):
                raise ValueError("expected one shared wrong result and distinct correct results")
            for i, given in enumerate((left, right)):
                question = story.format(*given)
                for j, values in enumerate([*mixed, None]):
                    attempt, target = NEUTRAL, None
                    if values:
                        attempt = work.format(*values) + f" My answer is {int(totals[2])}."
                        target = i ^ j
                        if (numbers(attempt) != (*values, totals[2]) or numbers(question) != given
                                or first_mismatch(question, attempt) != target):
                            raise ValueError("target differs from written work")
                    yield dict(block=block, family=family, story=i, work=j, target=target,
                               question=question, student_work=attempt, hints=hints)


def decision(margin):
    if not math.isfinite(margin):
        raise ValueError("nonfinite preference")
    if abs(margin) <= EPS:
        return None
    return int(margin < 0)


def analyze(scores):
    """Each row contains two wordings, each with log scores in role order."""
    rows = list(cases())
    if len(scores) != len(rows):
        raise ValueError("incomplete experiment")
    margins = {}
    for item, pair in zip(rows, scores, strict=True):
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(not isinstance(v, list) or len(v) != 2 for v in pair)
                or any(type(n) not in (int, float) or not math.isfinite(n) or n > 0
                       for v in pair for n in v)):
            raise ValueError("invalid log scores")
        margins[item["block"], item["story"], item["work"]] = [a - b for a, b in pair]
    result = {}
    for method in ("direct", "centered"):
        exact, ties, changes, complete, groups = [0, 0], [0, 0], 0, [Counter(), Counter()], Counter()
        stable, first = 0, [0, 0]
        for row in rows:
            block, i, j = row["block"], row["story"], row["work"]
            if j == 2:
                continue
            votes = []
            for form in range(2):
                m = margins[block, i, j][form]
                if method == "centered":
                    m -= margins[block, i, 2][form]
                vote = decision(m)
                votes.append(vote)
                ties[form] += vote is None
                first[form] += vote == 0
                if vote == row["target"]:
                    exact[form] += 1
                    complete[form][block] += 1
                    groups[block] += 1
            changes += votes[0] != votes[1]
            stable += votes[0] == votes[1] == row["target"]
        result[method] = dict(correct=exact, tied=ties, first_chosen=first,
                              all_four=[sum(n == 4 for n in counts.values()) for counts in complete],
                              changed_wording=changes, both_wordings_correct=stable,
                              all_eight=sum(n == 8 for n in groups.values()),
                              both_by_family={k: sum(groups[f"{k}-{i}"] == 8 for i in range(3))
                                              for k in BLOCKS})
    return result
