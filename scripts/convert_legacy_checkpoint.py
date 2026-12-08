"""Convert an upstream OpenFS generator ``best_model.pth`` to the safetensors layout."""

import argparse

from openfs_ja.checkpoint import convert_legacy_checkpoint
from openfs_ja.configuration import GeneratorConfig, ModelConfig
from openfs_ja.tokenizer import Tokenizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pth")
    ap.add_argument("out_dir")
    ap.add_argument("--vocab", default="english", choices=["english", "japanese"])
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    args = ap.parse_args()
    cfg = ModelConfig(
        generator=GeneratorConfig(
            d_model=args.d_model, num_layers=args.layers, nhead=args.heads, dim_feedforward=args.ff
        )
    )
    convert_legacy_checkpoint(args.pth, args.out_dir, getattr(Tokenizer, args.vocab)(), cfg)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
