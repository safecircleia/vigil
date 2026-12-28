"""Split a Vigil checkpoint into a plain ModernBertModel dir (convertible to GGUF) plus a head sidecar.

llama.cpp only knows the encoder backbone. The question head (2 transformer layers, type embedding,
scorer, temperatures) has no GGUF architecture, so it is saved next to it as safetensors.
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

ENCODER_PREFIX = "encoder."


def split(model_dir: Path, out_dir: Path) -> None:
    enc, head = {}, {}
    with safe_open(model_dir / "model.safetensors", "pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key).contiguous()
            if key.startswith(ENCODER_PREFIX):
                enc[key[len(ENCODER_PREFIX):]] = tensor
            else:
                head[key] = tensor
    if not enc or not head:
        raise SystemExit(f"unexpected checkpoint layout: {len(enc)} encoder, {len(head)} head tensors")

    hf_dir = out_dir / "hf_encoder"
    hf_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((model_dir / "encoder" / "config.json").read_text())
    config["architectures"] = ["ModernBertModel"]
    config["dtype"] = "float16"
    (hf_dir / "config.json").write_text(json.dumps(config, indent=2))
    save_file(enc, hf_dir / "model.safetensors", metadata={"format": "pt"})
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(model_dir / "tokenizer" / name, hf_dir / name)
    save_file(head, out_dir / "vigil_head.safetensors", metadata={"format": "pt"})
    print(f"encoder tensors: {len(enc)}, head tensors: {len(head)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    split(args.model, args.out_dir)
