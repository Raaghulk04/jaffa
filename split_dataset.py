"""Create a reproducible random 80/20 train/test split from filtered matches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset import load_filtered_matches, split_matches_random


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Randomly split filtered matches into 80% train and 20% test suites."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/filtered_matches.json"),
        help="Input filtered matches JSON (default: data/filtered_matches.json)",
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("data/train_matches.json"),
        help="Output path for 80%% training suite (default: data/train_matches.json)",
    )
    parser.add_argument(
        "--test-out",
        type=Path,
        default=Path("data/test_matches.json"),
        help="Output path for 20%% test suite (default: data/test_matches.json)",
    )
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    matches = load_filtered_matches(args.input)
    train_matches, test_matches = split_matches_random(
        matches, train_frac=args.train_frac, seed=args.seed
    )

    args.train_out.parent.mkdir(parents=True, exist_ok=True)
    args.test_out.parent.mkdir(parents=True, exist_ok=True)

    with args.train_out.open("w", encoding="utf-8") as f:
        json.dump(train_matches, f, indent=2)
    with args.test_out.open("w", encoding="utf-8") as f:
        json.dump(test_matches, f, indent=2)

    print(
        f"Random {int(args.train_frac * 100)}/{100 - int(args.train_frac * 100)} split "
        f"(seed={args.seed}): {len(train_matches)} train -> {args.train_out}, "
        f"{len(test_matches)} test -> {args.test_out}"
    )


if __name__ == "__main__":
    main()
