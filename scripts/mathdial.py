"""Deterministic MathDial parsing and partitioning. No filesystem or network I/O."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def digest(raw):
    return sha256(raw).hexdigest()


def key(*values):
    return digest(encode(values))


# Keep exponents, units, mathematical operators and numeric values distinct.
_WIDTH = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
_WIDTH[ord("−")] = ord("-")


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).translate(_WIDTH).split())


def canonical(text):
    return clean(text).casefold()


def template(question):
    """A second, intentionally broader key, never used as a model input."""
    tokens = re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]", clean(question))
    return tuple(
        "#number" if t[0].isdigit() else "#name" if t.istitle() else t.casefold()
        for t in tokens
    )


def text_field(record, field):
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid_" + field)
    return value.strip()


_ACT = re.compile(r"^\s*\((?:focus|probing|telling|generic)\)\s*")


def parse_turns(conversation, profile=""):
    parts = conversation.split("|EOM|")
    if not parts[-1].strip():
        parts.pop()
    turns = []
    roles = {"teacher": "assistant", "student": "user"}
    fields = [part.strip().partition(":") for part in parts]
    speakers = {speaker.strip().casefold() for speaker, _, _ in fields}
    # A simulated student's name is sometimes used instead of the literal role.
    # Use the profile solely for this check and never export it or the speaker label.
    if len(speakers) == 2 and "teacher" in speakers and "student" not in speakers:
        alias, = speakers - {"teacher"}
        if (alias.isalpha() and isinstance(profile, str)
                and re.findall(r"\w+", profile.casefold())[:1] == [alias]
                and alias not in {"system", "assistant", "teacher", "tutor"}):
            roles[alias] = "user"
    for speaker, sep, text in fields:
        name = speaker.strip().casefold()
        role = roles.get(name)
        if not sep or not role:
            raise ValueError("unknown_speaker")
        if role == "assistant":
            text = _ACT.sub("", text)
        elif _ACT.match(text):
            raise ValueError("conflicting_speaker")
        if not text.strip():
            raise ValueError("empty_turn")
        if re.search(r"\b(?:Teacher|Student):", text):
            raise ValueError("embedded_role")
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n" + text.strip()
        else:
            turns.append({"role": role, "content": text.strip()})
    if {m["role"] for m in turns} != {"assistant", "user"}:
        raise ValueError("incomplete_dialogue")
    return turns


@dataclass
class Row:
    number: int
    sha: str
    qid: str
    question: str
    attempt: str
    turns: list
    answer: str

    @property
    def identity(self):
        return (self.qid, canonical(self.question))

    def fingerprints(self):
        """Include every possible teacher-input prefix, even across different qids."""
        yield "qid", self.qid
        yield "question", canonical(self.question)
        yield "template", template(self.question)
        yield "initial_work", canonical(self.attempt)
        history = []
        for turn in self.turns:
            if turn["role"] == "assistant":
                yield "prefix", key(canonical(self.attempt), history)
            history.append((turn["role"], canonical(turn["content"])))
        yield "dialogue", key(history)
        yield "example", key(canonical(self.question), canonical(self.attempt), history)


def parse_row(number, line):
    try:
        record = json.loads(line)
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("invalid_json") from None
    if not isinstance(record, dict):
        raise ValueError("invalid_record")
    qid = record.get("qid")
    if type(qid) not in (str, int) or not str(qid).strip():
        raise ValueError("invalid_qid")
    return Row(
        number, digest(line), canonical(str(qid)), text_field(record, "question"),
        text_field(record, "student_incorrect_solution"),
        parse_turns(text_field(record, "conversation"), record.get("student_profile")),
        text_field(record, "ground_truth"),
    )


def near_pairs(templates, review_pct, merge_pct):
    """Enumerate all qualifying Jaccard pairs of token trigram sets, without sampling."""
    postings = defaultdict(list)
    sizes = {}
    for pattern in sorted(templates):
        shingles = {pattern[i:i+3] for i in range(len(pattern) - 2)} or {pattern}
        sizes[pattern] = len(shingles)
        common = Counter()
        for shingle in shingles:
            common.update(postings[shingle])
            postings[shingle].append(pattern)
        for other, shared in common.items():
            union = len(shingles) + sizes[other] - shared
            if 100 * shared >= review_pct * union:
                yield pattern, other, 100 * shared >= merge_pct * union


def components(rows, config):
    # Union-find tracks transitive links across otherwise independent signals.
    parent = {row.number: row.number for row in rows}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def link(i, j):
        a, b = sorted((root(i), root(j)))
        parent[b] = a

    owners = defaultdict(dict)
    duplicates = set()
    for row in rows:
        for kind, value in row.fingerprints():
            other = owners[kind].setdefault(value, row.number)
            if kind == "example" and other != row.number:
                duplicates.add(row.number)
            link(row.number, other)

    patterns = owners["template"]
    borderline = []
    pairs = list(near_pairs(patterns, config["review_pct"], config["merge_pct"]))
    for a, b, merge in pairs:
        if merge:
            link(patterns[a], patterns[b])
        else:
            borderline.append((patterns[a], patterns[b]))
    # Quarantine whole components on both sides of any unresolved match.
    ambiguous = {root(i) for a, b in borderline if root(a) != root(b) for i in (a, b)}
    groups = defaultdict(list)
    removed = {}
    for row in rows:
        if root(row.number) in ambiguous:
            removed[row.number] = "ambiguous_similarity"
        elif row.number in duplicates:
            removed[row.number] = "repeated_example"
        else:
            groups[root(row.number)].append(row)
    members = {key(sorted({r.identity for r in group})): group for group in groups.values()}
    return members, removed, pairs


def allocate(groups, config):
    """Largest remainder, with fixed tie order. Shuffle validation independently."""
    names = ("train", "validation", "test")
    weights = [Fraction(str(config["group_fractions"][name])) for name in names]
    if min(weights) <= 0 or sum(weights) != 1:
        raise ValueError("invalid split fractions")
    seed = config["split_seed"]
    order = sorted(groups, key=lambda g: (key(seed, "split", g), g))
    exact = [w * len(order) for w in weights]
    counts = [int(x) for x in exact]
    ranked = sorted(range(3), key=lambda i: (counts[i] - exact[i], i))
    for i in ranked[:len(order) - sum(counts)]:
        counts[i] += 1
    train, val, test = counts
    if min(train, val // 2, test) == 0:
        raise ValueError("too few independent groups")
    validation = sorted(order[train:train+val], key=lambda g: (key(seed, "validation", g), g))
    return {
        "train": order[:train], "prompt": validation[::2],
        "selection": validation[1::2], "test": order[train+val:],
    }


def audit(groups, allocation, pairs):
    """Fail closed on any overlap, including between the two validation subsets."""
    seen = {}
    owner = defaultdict(dict)
    for split, ids in allocation.items():
        for group in ids:
            if group in seen:
                raise ValueError("repeated group")
            seen[group] = split
            for row in groups[group]:
                for kind, value in row.fingerprints():
                    if owner[kind].setdefault(value, split) != split:
                        raise ValueError("overlap in " + kind)
    if set(seen) != set(groups):
        raise ValueError("unassigned group")
    for a, b, _ in pairs:
        left, right = owner["template"].get(a), owner["template"].get(b)
        if left and right and left != right:
            raise ValueError("unresolved near duplicate")


def partition(source, config):
    if not 0 < config["review_pct"] < config["merge_pct"] <= 100:
        raise ValueError("invalid similarity thresholds")
    lines = source.splitlines()
    valid, rejected = [], {}
    for n, line in enumerate(lines, 1):
        try:
            valid.append(parse_row(n, line))
        except ValueError as error:
            rejected[n] = str(error)
    groups, removed, pairs = components(valid, config)
    rejected.update(removed)
    assigned = [r.number for rows in groups.values() for r in rows]
    if sorted(assigned + list(rejected)) != list(range(1, len(lines) + 1)):
        raise ValueError("source row reconciliation failed")
    allocation = allocate(groups, config)
    audit(groups, allocation, pairs)
    return groups, allocation, rejected, {
        "source_rows": len(lines),
        "excluded": dict(Counter(rejected.values())),
        "groups": len(groups),
        "near_pairs_merged": sum(merge for _, _, merge in pairs),
        "near_pairs_borderline": sum(not merge for _, _, merge in pairs),
        "cross_split_conflicts": 0,
        "splits": {
            name: {"groups": len(ids), "rows": sum(len(groups[g]) for g in ids)}
            for name, ids in allocation.items()
        },
    }
