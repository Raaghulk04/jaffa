"""Evaluate a trained encoder-decoder checkpoint on the held-out 20% test suite."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import (
    InningsChaseDataset,
    MatchVocab,
    collate_innings_pair_batch,
    is_post_impact_rule,
    load_filtered_matches,
)
from encoder import InningsEncoderDecoder, ModelConfig
from player_stats import PlayerFormIndex
from train_encoder import evaluate


def _run_eval_split(
    name: str,
    matches: list[dict],
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    model: InningsEncoderDecoder,
    batch_size: int,
    device: torch.device,
) -> None:
    ds = InningsChaseDataset(matches, vocab, form_index=form_index)
    if len(ds) == 0:
        print(f"{name}: 0 chase matches")
        return

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_innings_pair_batch,
    )
    metrics = evaluate(model, loader, device)
    print(f"\n[{name}] {len(ds)} chase matches | device={device}")
    print(
        f"1st Inn: Total MAE={metrics['enc_total_mae']:.2f} runs | "
        f"Win MSE={metrics['enc_win_mse']:.4f} | Win acc={metrics['enc_win_acc']:.3f}"
    )
    print(
        f"2nd Inn: 7-class CE={metrics['outcome_loss']:.4f} | 7-class acc={metrics['outcome_acc']:.3f} | "
        f"Win MSE={metrics['win_mse']:.4f} | Win acc={metrics['win_acc']:.3f} | "
        f"Final-ball Win MSE={metrics['final_win_mse']:.4f} | Final-ball Win acc={metrics['final_win_acc']:.3f}"
    )
    print("Per-class 7-outcome accuracy (support):")
    for label, acc in metrics["per_class_acc"].items():
        support = metrics["per_class_total"][label]
        print(f"  {label:>6}: acc={acc:.3f} (n={support})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved encoder-decoder checkpoint on the test suite."
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=Path("data/test_matches.json"),
        help="Path to the 20%% test suite JSON (default: data/test_matches.json)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("data/encoder_decoder_checkpoint.pt"),
        help="Path to trained model checkpoint (default: data/encoder_decoder_checkpoint.pt)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)

    cfg = ModelConfig.from_dict(ckpt["config"])
    vocab = MatchVocab.from_dict(ckpt["vocab"])
    form_index = (
        PlayerFormIndex.from_dict(ckpt["form_index"]) if "form_index" in ckpt else None
    )

    model = InningsEncoderDecoder(
        cfg,
        win_loss_weight=float(ckpt.get("win_loss_weight", 2.0)),
        enc_loss_weight=float(ckpt.get("enc_loss_weight", 1.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_matches = load_filtered_matches(args.test_data)
    _run_eval_split(
        "Full 20% Test Suite", test_matches, vocab, form_index, model, args.batch_size, device
    )

    post_impact_matches = [m for m in test_matches if is_post_impact_rule(m["info"])]
    if post_impact_matches and len(post_impact_matches) < len(test_matches):
        _run_eval_split(
            "Post-Impact Rule Subset (2023+)",
            post_impact_matches,
            vocab,
            form_index,
            model,
            args.batch_size,
            device,
        )


if __name__ == "__main__":
    main()
