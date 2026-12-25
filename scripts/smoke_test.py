"""Offline loading and generation check. Defaults to disposable random Qwen3 weights."""

import argparse
import json
import os
import tempfile
import tomllib
from dataclasses import asdict
from pathlib import Path

from scripts.check_gpu import check_gpu

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "configs/study.toml").read_text())
QUANTIZATION = STUDY["model"]["quantization"]


def local_checkpoint(value: str) -> Path:
    """Reject Hub IDs, missing files and incompatible checkpoints before MLX import."""
    path = Path(value).expanduser().resolve()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise argparse.ArgumentTypeError(f"expected local {name} under {path}")
    if not any(f.is_file() for f in path.glob("model*.safetensors")):
        raise argparse.ArgumentTypeError("expected local MLX model weights")
    config = json.loads((path / "config.json").read_text())
    expected = {
        "model_type": "qwen3",
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "quantization": QUANTIZATION,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise argparse.ArgumentTypeError("expected an MLX 4-bit Qwen3-4B conversion")
    return path


def write_fixture(path: Path):
    """Exercise the actual Qwen3 implementation with two small random layers."""
    import mlx.nn as nn
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokens = ["<unk>", "<eos>", "user", "assistant", "What", "is", "2", "+", "?"]
    tokens.extend(f"word{i}" for i in range(64 - len(tokens)))
    vocab = {word: i for i, word in enumerate(tokens)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", eos_token="<eos>",
        chat_template=(
            "{% for msg in messages %}{{ msg.role }} {{ msg.content }} {% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )
    tokenizer.save_pretrained(path)
    args = ModelArgs(
        model_type="qwen3", hidden_size=128, num_hidden_layers=2,
        intermediate_size=256, num_attention_heads=2, num_key_value_heads=1,
        head_dim=64, vocab_size=len(tokens), max_position_embeddings=128,
        rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=True,
    )
    model = Model(args)
    nn.quantize(model, **QUANTIZATION)
    model.save_weights(str(path / "model.safetensors"))
    config = dict(asdict(args), quantization=QUANTIZATION, eos_token_id=vocab["<eos>"])
    (path / "config.json").write_text(json.dumps(config))


def generate(path: Path):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(
        str(path), tokenizer_config={"local_files_only": True, "trust_remote_code": False},
        trust_remote_code=False,
    )
    projection = model.layers[0].self_attn.q_proj
    if not isinstance(projection, nn.QuantizedLinear) or projection.bits != 4:
        raise RuntimeError("Expected a 4-bit query projection after reload")
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2 ?"}],
        tokenize=True, add_generation_prompt=True,
        enable_thinking=STUDY["model"]["enable_thinking"],
    )
    limit = STUDY["smoke"]["max_tokens"]
    responses = list(stream_generate(
        model, tokenizer, prompt, max_tokens=limit, sampler=make_sampler(temp=0.0)
    ))
    mx.synchronize(mx.gpu)
    text = "".join(r.text for r in responses)
    if not text.strip() or not 1 <= len(responses) <= limit:
        raise RuntimeError("Generation was empty or exceeded the smoke budget")
    if not all(mx.isfinite(r.logprobs[r.token]).item() for r in responses):
        raise RuntimeError("Non-finite generated token probability")
    return {
        "layers": len(model.layers), "bits": projection.bits,
        "prompt_tokens": len(prompt), "generated_tokens": len(responses),
        "finish_reason": responses[-1].finish_reason, "text": text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=local_checkpoint, help="Existing local MLX conversion only")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    gpu = check_gpu()
    import mlx.core as mx

    seed = STUDY["smoke"]["seed"]
    mx.random.seed(seed)
    if args.model_dir:
        kind = "local-checkpoint"
        result = generate(args.model_dir)
    else:
        kind = "random-fixture"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            write_fixture(path)
            result = generate(path)
    print(json.dumps({"kind": kind, "gpu": gpu["name"], "seed": seed, **result}, indent=2))


if __name__ == "__main__":
    main()
