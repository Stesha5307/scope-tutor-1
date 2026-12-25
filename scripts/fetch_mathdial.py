"""Fetch only the pinned MathDial training file and its provenance, without Hub caches."""

import json
import re
import tempfile
import tomllib
from hashlib import sha1
from pathlib import Path
from urllib.request import urlopen

from scripts.mathdial import digest, encode

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = tomllib.loads((ROOT / "configs/study.toml").read_text())["data"]
RECEIPT = ROOT / "configs/mathdial.lock.json"


def validate_metadata(metadata):
    revision = SETTINGS["revision"]
    if metadata["sha"] != revision or metadata["id"] != "eth-nlped/mathdial":
        raise ValueError("unexpected dataset revision or repository")
    if metadata["cardData"]["license"] != "cc-by-4.0":
        raise ValueError("license mismatch")
    entry, = [x for x in metadata["siblings"] if x["rfilename"] == "train.jsonl"]
    return entry


def verify_blob(entry, data):
    if len(data) != entry["size"]:
        raise ValueError("source size mismatch")
    if entry.get("lfs"):
        if digest(data) != entry["lfs"]["sha256"]:
            raise ValueError("LFS checksum mismatch")
    else:
        # Match the existing Git blob identifier from the pinned tree.
        blob = sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob != entry["blobId"]:
            raise ValueError("source blob mismatch")


def fetch():
    target = ROOT / "data/raw/mathdial"
    if target.exists() or (ROOT / "data/splits/lock.json").exists():
        raise FileExistsError("refusing to replace a source or reopen a sealed build")
    revision = SETTINGS["revision"]
    if (SETTINGS["id"], SETTINGS["source_file"]) != ("eth-nlped/mathdial", "train.jsonl"):
        raise ValueError("only the approved training source is permitted")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("need an immutable revision")
    api = f"https://huggingface.co/api/datasets/eth-nlped/mathdial/revision/{revision}?blobs=true"
    with urlopen(api, timeout=45) as response:
        entry = validate_metadata(json.load(response))
    url = f"https://huggingface.co/datasets/eth-nlped/mathdial/resolve/{revision}/train.jsonl"
    with urlopen(url, timeout=90) as response:
        data = response.read(entry["size"] + 1)
    verify_blob(entry, data)
    record = {
        "url": url, "revision": revision, "sha256": digest(data),
        "license": "cc-by-4.0", "metadata": entry,
    }
    if RECEIPT.exists() and json.loads(RECEIPT.read_bytes())["source_sha256"] != digest(data):
        raise ValueError("source disagrees with the committed lock")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "mathdial"
        stage.mkdir(mode=0o700)
        for name, payload in (("train.jsonl", data), ("source.json", encode(record))):
            item = stage / name
            item.write_bytes(payload)
            item.chmod(0o400)
        stage.rename(target)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    fetch()
