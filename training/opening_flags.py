"""Conservative review cues for the first teacher turn. No dataset access."""

import re


_GREETING = re.compile(
    r"(?i:hi|hello|hey|dear)(?:,? ([^\W\d_]{2,}))? *(?:[,.!?:]+ *|$)"
)
_NON_NAMES = set("""
    there again all everyone class friend friends student students learner learners
    teacher tutor buddy team folks kids dear welcome thanks please good great okay ok
    how what when where why which who can could would will do did are is now so first
""".split())
_GENERAL = re.compile(
    r"(?:(?:can|could|would|will) you )?(?:please,? )?"
    r"(?:(?:walk|talk|guide) me through|explain) (?:your|the) (?:solution|answer|work)"
    r"(?: to (?:this|the) problem)?(?:,? (?:step by step|please))? *[.!?]*"
)


def opening_flags(question: str, work: str, opening: str) -> set[str]:
    """Flag a possible unintroduced name and/or a wholly generic request."""
    flags = set()
    text = " ".join(opening.split())
    greeting = _GREETING.match(text)
    if greeting:
        name = greeting[1]
        if name and name.istitle() and name.casefold() not in _NON_NAMES:
            visible = re.findall(r"\w+", f"{question} {work}".casefold())
            if name.casefold() not in visible:
                flags.add("name")
        text = text[greeting.end():]
    if _GENERAL.fullmatch(text.casefold()):
        flags.add("general")
    return flags
