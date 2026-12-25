"""Screen short-study practice cases separately from model inference."""

import json
import os

from scripts.audit_inputs import OUT as ORIGINAL, check_pair
from scripts.data_store import load_development, load_prompt_references
from scripts.fetch_qwen import SOURCE, checksum
from scripts.mathdial import digest, encode
from scripts.short_study import AUDIT, eligible, fingerprint, fresh, render_ids, versions


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.umask(0o077)
    from transformers import AutoTokenizer

    previous = json.loads(ORIGINAL.read_bytes())
    screened = fresh(load_development("prompt"))
    planned = eligible(screened)
    design = fingerprint(planned)
    if design["original"] != previous["protocol"]:
        raise ValueError("original study changed")
    for name, sha in previous["tokenizer"].items():
        if checksum(SOURCE / name) != sha:
            raise ValueError("different tokenizer")
    tok = AutoTokenizer.from_pretrained(str(SOURCE), local_files_only=True, trust_remote_code=False)
    if digest(tok.chat_template.encode()) != previous["template_digest"]:
        raise ValueError("different template")
    refs = {r["record_id"]: r for r in load_prompt_references()}
    repeats = sum(check_pair(row, refs[row["record_id"]]) for _, row in screened)
    texts = versions()
    lengths = [len(render_ids(tok, row, text)) for _, row in screened for text in texts.values()]
    result = {"protocol": design, "tokenizer": previous["tokenizer"],
              "template_digest": previous["template_digest"], "screened": len(screened),
              "eligible": len(planned), "repetitions": repeats, "templates": len(lengths),
              "tokens": [min(lengths), max(lengths)]}
    AUDIT.parent.mkdir(parents=True, exist_ok=True)
    if AUDIT.exists():
        if AUDIT.read_bytes() != encode(result):
            raise ValueError("audit differs from preserved copy")
    else:
        with AUDIT.open("xb") as handle:
            handle.write(encode(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
