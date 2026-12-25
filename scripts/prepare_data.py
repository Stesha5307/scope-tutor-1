"""Build once from pinned training bytes. After sealing, only --verify is available."""

import argparse
import json
import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.data_store import STAGES, artifact_bytes, event, pinned_receipt
from scripts.fetch_mathdial import ROOT, SETTINGS, verify_blob
from scripts.mathdial import digest


def independent_receipt(source):
    # Run in a fresh interpreter with a separate hash seed and no shared caches.
    return artifact_bytes(source, SETTINGS)[1]


def read_verified_source(root):
    folder = root / "data/raw/mathdial"
    metadata = json.loads((folder / "source.json").read_bytes())
    if (metadata["revision"] != SETTINGS["revision"]
            or metadata["license"] != "cc-by-4.0"
            or metadata["metadata"]["rfilename"] != "train.jsonl"):
        raise ValueError("unexpected source metadata")
    source = (folder / "train.jsonl").read_bytes()
    verify_blob(metadata["metadata"], source)
    if digest(source) != metadata["sha256"]:
        raise ValueError("source checksum mismatch")
    return source


def build(root=ROOT):
    dev = root / SETTINGS["development_dir"]
    sealed = root / SETTINGS["sealed_dir"]
    lock = root / "data/splits/lock.json"
    original = root / "data/raw/mathdial/train.jsonl"
    tracked = root / "configs/mathdial.lock.json"
    for path in (dev, sealed, lock, original, tracked):
        if path.resolve() != path or not path.is_relative_to(root):
            raise PermissionError("unexpected build location")
    if any(path.exists() for path in (lock, sealed, dev)):
        event(root, "rebuild_denied")
        raise FileExistsError("existing build or holdout, refusing to read the source")
    event(root, "construction_started")
    source = read_verified_source(root)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as worker:
        second = worker.submit(independent_receipt, source)
        files, receipt = artifact_bytes(source, SETTINGS)
        if second.result() != receipt:
            raise ValueError("independent builds differ")
    if tracked.exists() and tracked.read_bytes() != receipt:
        raise ValueError("regenerated split differs from the published local lock")
    metadata = json.loads(receipt)
    event(root, "builds_matched", source_sha256=digest(source), lock_sha256=digest(receipt))
    # All reads of held-out bytes finish in staging, before publishing any split.
    with tempfile.TemporaryDirectory(dir=root / "data") as tmp:
        base = Path(tmp)
        for relative, content in files.items():
            stage, name = relative.split("/")
            if stage not in (*STAGES, "test"):
                raise ValueError("unexpected stage")
            folder = base / "sealed" if stage == "test" else base / "dev" / stage
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            item = folder / name
            item.write_bytes(content)
            if digest(item.read_bytes()) != metadata["files"][relative]:
                raise ValueError("staging verification failed")
            item.chmod(0 if stage == "test" else 0o400)
        local = base / "lock.json"
        local.write_bytes(receipt)
        local.chmod(0o400)
        if not tracked.exists():
            with tracked.open("xb") as handle:
                handle.write(receipt)
        (base / "sealed").rename(sealed)
        sealed.chmod(0)
        original.chmod(0)
        (base / "dev").rename(dev)
        local.rename(lock)
    event(root, "sealed", lock_sha256=digest(receipt))
    return metadata


def verify(root=ROOT):
    receipt = pinned_receipt(root)
    for path in (root / "data/raw/mathdial/train.jsonl", root / SETTINGS["sealed_dir"]):
        if path.is_symlink() or path.stat().st_mode & 0o777:
            raise PermissionError("mixed source or test access is enabled")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="inspect locks and permissions only")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.verify:
        build()
    receipt = verify()
    print(json.dumps(receipt["statistics"], indent=2))
    print("Lock SHA-256", digest((ROOT / "data/splits/lock.json").read_bytes()))


if __name__ == "__main__":
    main()
