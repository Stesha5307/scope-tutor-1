"""Local-only split files and a fail-closed reader for development stages."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from scripts.fetch_mathdial import ROOT, SETTINGS
from scripts.mathdial import digest, encode, key, partition

STAGES = ("train", "prompt", "selection")
VERSION = 1


def artifact_bytes(source, settings):
    """Return a byte-level manifest plus separate examples, references and row maps."""
    groups, allocation, rejected, stats = partition(source, settings)
    files = {}
    for split, ids in allocation.items():
        records, references, manifest = [], [], []
        for gid in ids:
            for row in sorted(groups[gid], key=lambda r: r.number):
                identity = {"group_id": gid, "record_id": key(row.number, row.sha)}
                visible = dict(identity, question=row.question, student_work=row.attempt)
                private = dict(identity, ground_truth=row.answer)
                # Later dialogue is withheld from the validation and test input files.
                (visible if split == "train" else private)["turns"] = row.turns
                records.append(encode(visible))
                references.append(encode(private))
                manifest.append(encode(dict(identity, qid=row.qid, row=row.number, sha256=row.sha)))
        for name, lines in (("records", records), ("references", references), ("manifest", manifest)):
            files[f"{split}/{name}.jsonl"] = b"".join(lines)
    files["test/exclusions.jsonl"] = b"".join(
        encode({"row": i, "reason": rejected[i]}) for i in sorted(rejected)
    )
    receipt = {
        "format": VERSION, "source_sha256": digest(source),
        "dataset": settings["id"], "revision": settings["revision"],
        "seed": settings["split_seed"], "settings_sha256": digest(encode(settings)),
        "statistics": stats,
        "files": {name: digest(payload) for name, payload in files.items()},
    }
    return files, json.dumps(receipt, indent=2, sort_keys=True).encode() + b"\n"


def event(root, action, **details):
    entry = {"utc": datetime.now(timezone.utc).isoformat(), "action": action, **details}
    path = root / "data/splits/access.jsonl"
    if path.resolve() != path:
        raise PermissionError("refusing redirected access log")
    with path.open("ab") as log:
        log.write(encode(entry))


def pinned_receipt(root=ROOT):
    """Compare only non-content metadata. Never open the raw source or holdout."""
    path = root / "data/splits/lock.json"
    tracked = root / "configs/mathdial.lock.json"
    if path.resolve() != path or tracked.resolve() != tracked:
        raise PermissionError("refusing redirected lock")
    receipt = path.read_bytes()
    if receipt != tracked.read_bytes():
        raise ValueError("local and committed split receipts differ")
    metadata = json.loads(receipt)
    if metadata["format"] != VERSION or metadata["settings_sha256"] != digest(encode(SETTINGS)):
        raise ValueError("different data protocol")
    return metadata


def load_development(stage, *, root=ROOT):
    """Read one stage by name. No user-provided path, reference reader or test option."""
    root = Path(root).resolve()
    if stage not in STAGES:
        event(root, "denied_unknown_stage")
        raise PermissionError("choose train, prompt or selection")
    return _read_stage(root, stage, "records.jsonl")


def load_prompt_references(*, root=ROOT):
    """For the separate audit and grading process only. Never pass to generation."""
    return _read_stage(Path(root).resolve(), "prompt", "references.jsonl")


def _read_stage(root, stage, filename):
    records = stage in STAGES and filename == "records.jsonl"
    references = stage == "prompt" and filename == "references.jsonl"
    if not (records or references):
        raise PermissionError("unavailable data file")
    path = root / SETTINGS["development_dir"] / stage / filename
    try:
        expected = pinned_receipt(root)["files"][f"{stage}/{filename}"]
        if path.resolve() != path or not path.is_relative_to(root / "data/processed"):
            raise PermissionError("refusing redirected development path")
        if not path.is_file() or path.stat().st_nlink != 1:
            raise PermissionError("expected a regular development file without additional links")
        event(root, "development_read", stage=stage, file=filename)
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as handle:
            raw = handle.read()
        if digest(raw) != expected:
            raise ValueError("development checksum mismatch")
        return [json.loads(line) for line in raw.splitlines()]
    except (OSError, ValueError, KeyError):
        event(root, "development_failure", stage=stage)
        raise
