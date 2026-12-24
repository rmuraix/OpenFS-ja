"""Extract MediaPipe hand landmarks from a local ub-MOJI copy into a resumable cache.

Re-run the same command to resume. The dataset is gated and non-commercial: keep the cache
private and do not redistribute it.
"""

import argparse
import logging

from openfs_ja.data import assert_no_overlap, split_by_group
from openfs_ja.data.adapters.ubmoji import build_sources
from openfs_ja.preprocessing import LandmarkCache, MediaPipeHands, extract_to_cache


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root", required=True, help="ub-MOJI directory (annotations.toml, continuous/)"
    )
    ap.add_argument("--out", default="cache/ubmoji")
    ap.add_argument("--subsets", nargs="+", default=["sequences", "words"])
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1], help="train val test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--select",
        choices=["score", "raised"],
        default="raised",
        help="hand kept per frame: highest wrist in the image (the signing hand) or best score",
    )
    ap.add_argument(
        "--rest-y",
        type=float,
        default=0.8,
        help="ignore hands whose wrist is below this image y (resting hand); negative = off",
    )
    ap.add_argument(
        "--shard",
        default="0/1",
        help="I/N: process every N-th clip (run N processes on one --out in parallel)",
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    sources = build_sources(args.root, tuple(args.subsets))
    groups = [s.group for s in sources]
    splits = split_by_group(groups, tuple(args.ratios), args.seed)  # split by participant
    assert_no_overlap(groups, splits)
    for name, idx in splits.items():
        for i in idx:
            sources[i].split = name
    print({k: len(v) for k, v in splits.items()}, "clips")

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    sources = sources[shard::n_shards]  # the split above used all clips, so shards share it
    extractor = MediaPipeHands(max_num_hands=2 if args.select == "raised" else 1)
    rest_y = None if args.rest_y < 0 else args.rest_y
    try:
        print(
            extract_to_cache(
                sources, extractor, LandmarkCache(args.out), select=args.select, rest_y=rest_y
            )
        )
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
