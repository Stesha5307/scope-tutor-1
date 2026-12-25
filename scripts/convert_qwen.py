"""One-time, offline MLX-LM conversion. Materialize one quantized block at a time."""

import json
import os
import resource
import shutil
import tempfile
from pathlib import Path

from scripts.check_gpu import snapshot
from scripts.fetch_qwen import CONVERTED, FILES, MODEL, ROOT, SOURCE, checksum
from scripts.smoke_test import local_checkpoint


def validate_files(directory, hashes):
    if {p.name for p in directory.iterdir()} != set(hashes):
        raise ValueError("Unexpected model directory contents")
    for name, expected in hashes.items():
        file = directory / name
        if file.is_symlink() or not file.is_file() or checksum(file) != expected:
            raise ValueError(f"Model file failed verification: {name}")


def source_identity():
    info = json.loads((SOURCE.parent / "source.json").read_bytes())
    if info != json.loads((ROOT / "configs/qwen.lock.json").read_bytes())["source"]:
        raise ValueError("unrecognized model receipt")
    if (info["model"] != MODEL["id"] or info["revision"] != MODEL["revision"]
            or set(info["sha256"]) != set(FILES) or info["license"] != "apache-2.0"):
        raise ValueError("Unexpected source identity")
    return info


def verify_conversion():
    info = json.loads((CONVERTED.parent / "conversion.json").read_bytes())
    if info["source"] != source_identity() or info["quantization"] != MODEL["quantization"]:
        raise ValueError("Unexpected conversion provenance")
    validate_files(CONVERTED, info["sha256"])
    local_checkpoint(str(CONVERTED))
    return info


def main():
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    os.umask(0o077)
    receipt = CONVERTED.parent / "conversion.json"
    if CONVERTED.exists() or receipt.exists():
        verify_conversion()
        print("Existing verified conversion. No files changed.")
        return
    source = source_identity()
    validate_files(SOURCE, source["sha256"])
    host = snapshot()
    import mlx.core as mx
    from mlx_lm.utils import load_model, quantize_model, save_config, save_model

    mx.set_cache_limit(128 * 1024**2)
    mx.reset_peak_memory()
    model, config = load_model(SOURCE, lazy=True, trust_remote_code=False)
    if config["model_type"] != "qwen3" or len(model.layers) != 36:
        raise ValueError("Expected a 36-block Qwen3 model")
    model, config = quantize_model(model, config, **MODEL["quantization"])
    for layer in [model.model.embed_tokens, *model.layers, model.model.norm]:
        mx.eval(layer.parameters())
        mx.synchronize(mx.gpu)
    with tempfile.TemporaryDirectory(dir=CONVERTED.parent) as tmp:
        stage = Path(tmp) / "converted"
        save_model(stage, model, donate_model=True)
        save_config(config, stage / "config.json")
        for name in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
                     "generation_config.json", "LICENSE"):
            shutil.copyfile(SOURCE / name, stage / name)
        local_checkpoint(str(stage))
        info = {
            "source": source, "quantization": MODEL["quantization"], "environment": host,
            "command": "python -m scripts.convert_qwen", "mlx_peak_bytes": mx.get_peak_memory(),
            "peak_rss_bytes_macos": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "sha256": {f.name: checksum(f) for f in stage.iterdir()},
        }
        staged_receipt = Path(tmp) / "conversion.json"
        staged_receipt.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        stage.rename(CONVERTED)
        staged_receipt.rename(receipt)
    print(f"Converted once. Peak MLX allocation {info['mlx_peak_bytes'] / 2**30:.2f} GiB.")


if __name__ == "__main__":
    main()
