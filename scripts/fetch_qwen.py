"""Fetch the public, pinned Qwen3-4B checkpoint into the ignored project directory."""

import hashlib
import json
import os
import re
import shutil
import time
import tomllib
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = tomllib.loads((ROOT / "configs/study.toml").read_text())["model"]
SOURCE = ROOT / "models/qwen3-4b"
CONVERTED = ROOT / "models/qwen3-4b-mlx-4bit"
FILES = (
    "LICENSE", "config.json", "generation_config.json", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json",
    *(f"model-{i:05}-of-00003.safetensors" for i in range(1, 4)),
)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_file(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"{path.name} size mismatch")
    sha = checksum(path)
    if entry.get("lfs"):
        if sha != entry["lfs"]["sha256"]:
            raise ValueError(f"{path.name} SHA-256 mismatch")
    else:
        identifier = hashlib.sha1(f"blob {entry['size']}\0".encode() + path.read_bytes())
        if identifier.hexdigest() != entry["blobId"]:
            raise ValueError(f"{path.name} Git blob mismatch")
    return sha


def validate(metadata):
    if metadata["id"] != MODEL["id"] or metadata["sha"] != MODEL["revision"]:
        raise ValueError("Unexpected checkpoint identity")
    if metadata["cardData"]["license"] != "apache-2.0":
        raise ValueError("Unexpected license")
    entries = {f["rfilename"]: f for f in metadata["siblings"]}
    for name in FILES:
        entry = entries[name]
        if name.endswith(".safetensors") and not entry.get("lfs", {}).get("sha256"):
            raise ValueError("Missing weight checksum")
    if sum(entries[f]["size"] for f in FILES) > 8_200_000_000:
        raise ValueError("Unexpected download size")
    return entries


def download(url, path, entry):
    if path.exists():
        return check_file(path, entry)
    part = path.with_suffix(path.suffix + ".part")
    size = entry["size"]
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset == size:
            break
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as r:
                if r.status == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Invalid resume range")
                elif r.status == 200:
                    offset = 0
                else:
                    raise ValueError("Unexpected response")
                with part.open("ab" if offset else "wb") as dest:
                    while chunk := r.read(4 << 20):
                        if dest.tell() + len(chunk) > size:
                            raise ValueError("Download exceeds pinned size")
                        dest.write(chunk)
            if part.stat().st_size == size:
                break
        except (OSError, HTTPException) as exc:
            if attempt == 3:
                raise
            print(f"Retrying {path.name} ({type(exc).__name__})", flush=True)
            time.sleep(2 ** attempt)
    sha = check_file(part, entry)
    part.rename(path)
    return sha


def main():
    rev = MODEL["revision"]
    if MODEL["id"] != "Qwen/Qwen3-4B" or not re.fullmatch("[0-9a-f]{40}", rev):
        raise ValueError("Only a pinned Qwen3-4B snapshot is supported")
    os.umask(0o077)
    if SOURCE.resolve() != SOURCE or shutil.disk_usage(ROOT).free < 14_000_000_000:
        raise RuntimeError("Check destination path and available disk")
    with urlopen(f"https://huggingface.co/api/models/Qwen/Qwen3-4B/revision/{rev}?blobs=true",
                 timeout=45) as r:
        entries = validate(json.load(r))
    SOURCE.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        print(f"Verifying {name} ({entries[name]['size']:,} bytes)", flush=True)
        hashes[name] = download(
            f"https://huggingface.co/Qwen/Qwen3-4B/resolve/{rev}/{name}",
            SOURCE / name, entries[name],
        )
    lock = {"model": MODEL["id"], "revision": rev, "license": "apache-2.0", "sha256": hashes}
    if lock != json.loads((ROOT / "configs/qwen.lock.json").read_bytes())["source"]:
        raise ValueError("snapshot differs from the study's pinned file hashes")
    (SOURCE.parent / "source.json").write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")
    print(f"Verified {len(hashes)} local files.")


if __name__ == "__main__":
    main()
