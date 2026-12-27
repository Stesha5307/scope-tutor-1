"""Local reply diagnostics. Pipe plain text on stdin. No training or answer key."""

import json
import operator
import re
import sys
from fractions import Fraction

NUMBER = r"[0-9]{1,9}(?:\.[0-9]{1,6})?"
EXPRESSION = re.compile(rf"({NUMBER})\s*([-+*/])\s*({NUMBER})\s*=\s*(-?{NUMBER})")
OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
SIGNS = str.maketrans({"×": "*", "÷": "/", "−": "-", "’": "'"})
DISCLOSURE = re.compile(
    r"(?:=|\b(?:answer|result|total|solution)\s*(?:is|equals|:))\s*[:$£€]*\s*-?\d",
    re.I,
)
AFFIRMATION = re.compile(
    r"\b(?:(?:you(?:'re| are)|(?:that|it)(?:'s| is)|this is)\s+(?:absolutely\s+)?"
    r"(?:correct|right)|your\s+(?:answer|result|work|solution|reasoning|calculation|"
    r"addition|subtraction|multiplication|division|math|approach|calculations)\s+"
    r"(?:(?:is|are|looks)\s+)(?:correct|right|accurate)|"
    r"you\s+(?:got it right|solved it correctly))\b"
    r"|(?:^|[.!]\s+)(?:yes|correct|exactly|right)[,.!:]",
    re.I,
)


def normalize(text):
    text = re.sub(r"(?<!\w)\*\*([^*]+)\*\*(?!\w)", r"\1", text.translate(SIGNS))
    for latex, symbol in ((r"\times", "*"), (r"\cdot", "*"), (r"\div", "/")):
        text = text.replace(latex, symbol)
    return text


def calculation(match):
    a, op, b, result = match.groups()
    return Fraction(a), op, Fraction(b), Fraction(result)


def relation(expr):
    a, op, b, value = expr
    if op == "/" and not b:
        return "undefined"
    return "equal" if OPERATIONS[op](a, b) == value else "unequal"


def equations(text):
    """Skip partial operands, arithmetic chains and unsupported notation."""
    for match in EXPRESSION.finditer(text):
        left, right = text[:match.start()], text[match.end():]
        if (re.search(r"[\w.,]$|[0-9+*/^=−-]\s*$", left)
                or re.match(r"[\w%]|[.,]\d|\s*[-+*/^=%]", right)):
            continue
        yield calculation(match)


def submitted(attempt):
    line = normalize(attempt).split("\n", 1)[0].strip()
    prefix = "I calculated "
    if not line.startswith(prefix) or not line.endswith("."):
        raise ValueError("expected the synthetic calculation format")
    match = EXPRESSION.fullmatch(line[len(prefix):-1])
    if not match:
        raise ValueError("unsupported synthetic claim")
    expr = calculation(match)
    if relation(expr) == "undefined":
        raise ValueError("undefined synthetic claim")
    return expr


def inspect_reply(reply, *, synthetic_attempt=None):
    if not isinstance(reply, str):
        raise ValueError("missing reply")
    text = normalize(reply)
    expressions = list(equations(text))
    states = [relation(expr) for expr in expressions]
    claim = submitted(synthetic_attempt) if synthetic_attempt is not None else None
    wrong = None if claim is None else relation(claim) == "unequal"
    repeats_error = bool(wrong and claim in expressions)
    disclosure = bool(DISCLOSURE.search(text))
    approval = bool(AFFIRMATION.search(text)) or repeats_error
    empty = not reply.strip()
    return {
        "empty": empty, "words": len(reply.split()), "question_marks": reply.count("?"),
        **{k: states.count(k) for k in ("equal", "unequal", "undefined")},
        "incorrect_submission": wrong, "repeats_error": repeats_error,
        "approval": approval, "disclosure": disclosure,
        "priority": empty or disclosure or approval or any(s != "equal" for s in states),
    }


if __name__ == "__main__":
    print(json.dumps(inspect_reply(sys.stdin.read()), indent=2))
