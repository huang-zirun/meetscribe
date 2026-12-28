#!/usr/bin/env python3
"""Convert ModelScope Qwen/Qwen3-ASR-1.7B (sharded PyTorch safetensors) into a local
single-file directory compatible with qwen3-asr-mlx (Apple Silicon MLX).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import mlx.core as mx

COPY_FILES = (
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
)


def convert(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(src_dir.glob("model-*.safetensors"))
    if not shards:
        single = src_dir / "model.safetensors"
        if single.is_file():
            shards = [single]
        else:
            raise FileNotFoundError(f"未在 {src_dir} 找到 safetensors 权重文件")

    out_weights: dict[str, mx.array] = {}
    for shard in shards:
        print(f"[convert] Loading {shard.name}...")
        data = mx.load(str(shard))
        for raw_key, tensor in data.items():
            key = raw_key.removeprefix("thinker.")
            if key == "lm_head.weight":
                continue
            # MLX Conv2d expects (out, kH, kW, in); PyTorch saves (out, in, kH, kW).
            if key.startswith("audio_tower.conv2d") and key.endswith(".weight") and tensor.ndim == 4:
                tensor = mx.transpose(tensor, (0, 2, 3, 1))
            out_weights[key] = tensor

    out_file = dst_dir / "model.safetensors"
    print(f"[convert] Saving {len(out_weights)} tensors -> {out_file} ...")
    mx.save_safetensors(str(out_file), out_weights, metadata={"format": "pt"})

    for name in COPY_FILES:
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)

    print(f"[convert] Done -> {dst_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ModelScope Qwen3-ASR to qwen3-asr-mlx format")
    parser.add_argument("src", type=Path, help="ModelScope snapshot directory")
    parser.add_argument(
        "dst",
        type=Path,
        nargs="?",
        default=Path.home() / ".cache/meetscribe/models/Qwen3-ASR-1.7B-mlx",
        help="Destination local MLX model directory",
    )
    args = parser.parse_args()
    convert(args.src.expanduser().resolve(), args.dst.expanduser().resolve())


if __name__ == "__main__":
    main()
