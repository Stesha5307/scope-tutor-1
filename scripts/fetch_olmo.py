"""Fetch or verify exactly one pinned 4-bit MLX reviewer. Only --download uses the network."""

import argparse
import json
import os
import shutil

from scripts.dialogue_sample import save
from scripts.fetch_qwen import ROOT, check_file, download

LOCK = ROOT / "configs/olmo.lock.json"
SOURCE = ROOT / "models/olmo-3-7b-instruct-mlx-4bit"
FILES = {"README.md", "chat_template.jinja", "config.json", "generation_config.json",
         "merges.txt", "model.safetensors", "model.safetensors.index.json",
         "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"}


def identity():
    lock = json.loads(LOCK.read_bytes())
    if (lock["model"] != "mlx-community/Olmo-3-7B-Instruct-4bit"
            or lock["revision"] != "d732c91ae02e90cd5d86e810fbeb9741794b4dd9"
            or lock["base_model"] != "allenai/Olmo-3-7B-Instruct"
            or lock["license"] != "apache-2.0" or set(lock["files"]) != FILES
            or sum(e["size"] for e in lock["files"].values()) != 4_115_715_983):
        raise ValueError("unexpected reviewer snapshot")
    if SOURCE.resolve() != SOURCE:
        raise ValueError("unexpected reviewer directory")
    return lock


def verify():
    lock = identity()
    if not SOURCE.is_dir() or {p.name for p in SOURCE.iterdir()} != FILES:
        raise ValueError("the complete pinned reviewer is required locally")
    hashes = {}
    for name, entry in lock["files"].items():
        path = SOURCE / name
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("unexpected reviewer file")
        hashes[name] = check_file(path, entry)
    config = json.loads((SOURCE / "config.json").read_bytes())
    if config["model_type"] != "olmo3" or config["quantization"]["bits"] != 4:
        raise ValueError("expected the 4-bit Olmo 3 conversion")
    return {k: v for k, v in lock.items() if k != "files"} | {"sha256": hashes}


def fetch():
    lock = identity()
    if shutil.disk_usage(ROOT).free < 6_000_000_000:
        raise RuntimeError("insufficient free disk space")
    SOURCE.mkdir(parents=True, exist_ok=True)
    allowed = FILES | {n + ".part" for n in FILES}
    if any(p.name not in allowed or p.is_symlink() or not p.is_file() or p.stat().st_nlink != 1
           for p in SOURCE.iterdir()):
        raise ValueError("unexpected file in reviewer directory")
    url = f"https://huggingface.co/{lock['model']}/resolve/{lock['revision']}"
    for name, entry in sorted(lock["files"].items(), key=lambda pair: pair[1]["size"]):
        print(f"Verifying {name} ({entry['size']:,} bytes)", flush=True)
        download(f"{url}/{name}", SOURCE / name, entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="retrieve the approved 4.12 GB snapshot")
    args = parser.parse_args()
    os.umask(0o077)
    if args.download:
        fetch()
    receipt = verify()
    save(SOURCE.parent / "olmo-source.json", receipt)
    print("Verified", len(receipt["sha256"]), "files at", receipt["revision"])


if __name__ == "__main__":
    main()
