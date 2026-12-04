"""Train the full-match 1st-innings encoder + 2nd-innings cross-attention decoder."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from dataset import (
    NEXT_BALL_OUTCOME_LABELS,
    NUM_OUTCOME_CLASSES,
    InningsChaseDataset,
    MatchVocab,
    collate_innings_pair_batch,
    load_filtered_matches,
    split_matches_random,
)
from encoder import InningsEncoderDecoder, ModelConfig
from player_stats import PlayerFormIndex


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move nested encoder-decoder batch tensors onto the target device."""
    out: dict[str, Any] = {
        "enc": {k: v.to(device) for k, v in batch["enc"].items()},
        "dec": {k: v.to(device) for k, v in batch["dec"].items()},
        "next_query": {k: v.to(device) for k, v in batch["next_query"].items()},
        "target_outcome": batch["target_outcome"].to(device),
        "target_win": batch["target_win"].to(device),
        "target_enc_win": batch["target_enc_win"].to(device),
        "target_enc_total": batch["target_enc_total"].to(device),
    }
    if "enc_next_query" in batch:
        out["enc_next_query"] = {
            k: v.to(device) for k, v in batch["enc_next_query"].items()
        }
    if "target_enc_outcome" in batch:
        out["target_enc_outcome"] = batch["target_enc_outcome"].to(device)
    return out


def evaluate(
    model: InningsEncoderDecoder,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 1st-innings projection/win and 2nd-innings next-ball/win metrics."""
    model.eval()
    total_loss = 0.0
    total_outcome_loss = 0.0
    total_win_mse = 0.0
    total_enc_win_mse = 0.0
    total_batches = 0

    outcome_correct = 0
    outcome_count = 0
    per_class_correct = [0] * NUM_OUTCOME_CLASSES
    per_class_total = [0] * NUM_OUTCOME_CLASSES

    win_correct = 0
    win_count = 0
    final_win_correct = 0
    final_win_sq_err = 0.0
    final_win_count = 0

    enc_win_correct = 0
    enc_win_count = 0
    enc_total_abs_err = 0.0
    enc_total_count = 0

    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch_to_device(raw_batch, device)
            outputs = model(batch)
            losses = model.compute_loss(outputs, batch)

            total_loss += losses["loss"].item()
            total_outcome_loss += losses["outcome_loss"].item()
            total_win_mse += losses["win_mse"].item()
            total_enc_win_mse += losses["enc_win_mse"].item()
            total_batches += 1

            outcome_mask = batch["target_outcome"] != -100
            if outcome_mask.any():
                preds = outputs["outcome_logits"].argmax(dim=-1)[outcome_mask]
                targets = batch["target_outcome"][outcome_mask]
                outcome_correct += (preds == targets).sum().item()
                outcome_count += targets.numel()
                for cls_idx in range(NUM_OUTCOME_CLASSES):
                    cls_mask = targets == cls_idx
                    if cls_mask.any():
                        per_class_total[cls_idx] += cls_mask.sum().item()
                        per_class_correct[cls_idx] += (preds[cls_mask] == cls_idx).sum().item()

            win_mask = batch["target_win"] >= 0
            if win_mask.any():
                win_preds = (outputs["win_prob"] >= 0.5).float()
                win_correct += (
                    (win_preds[win_mask] == batch["target_win"][win_mask]).sum().item()
                )
                win_count += win_mask.sum().item()

            lengths = batch["dec"]["attention_mask"].sum(dim=1) - 1
            for i in range(outputs["win_prob"].shape[0]):
                t_last = int(lengths[i].item())
                tgt = float(batch["target_win"][i, t_last].item())
                if tgt >= 0:
                    pred_p = float(outputs["win_prob"][i, t_last].item())
                    final_win_sq_err += (pred_p - tgt) ** 2
                    final_win_correct += int((pred_p >= 0.5) == (tgt >= 0.5))
                    final_win_count += 1

            enc_mask = batch["enc"]["attention_mask"]
            valid_enc_total = enc_mask & (batch["target_enc_total"] >= 0)
            if valid_enc_total.any():
                err_runs = (
                    (outputs["enc_proj_total"][valid_enc_total] - batch["target_enc_total"][valid_enc_total]).abs()
                    * 250.0
                )
                enc_total_abs_err += err_runs.sum().item()
                enc_total_count += valid_enc_total.sum().item()

            valid_enc_win = enc_mask & (batch["target_enc_win"] >= 0)
            if valid_enc_win.any():
                enc_win_preds = (outputs["enc_win_prob"] >= 0.5).float()
                enc_win_correct += (
                    (enc_win_preds[valid_enc_win] == batch["target_enc_win"][valid_enc_win]).sum().item()
                )
                enc_win_count += valid_enc_win.sum().item()

    denom = max(total_batches, 1)
    per_class_acc = {
        label: (
            per_class_correct[idx] / per_class_total[idx]
            if per_class_total[idx] > 0
            else 0.0
        )
        for idx, label in enumerate(NEXT_BALL_OUTCOME_LABELS)
    }
    return {
        "loss": total_loss / denom,
        "outcome_loss": total_outcome_loss / denom,
        "win_mse": total_win_mse / denom,
        "outcome_acc": outcome_correct / max(outcome_count, 1),
        "win_acc": win_correct / max(win_count, 1),
        "final_win_mse": final_win_sq_err / max(final_win_count, 1),
        "final_win_acc": final_win_correct / max(final_win_count, 1),
        "enc_total_mae": enc_total_abs_err / max(enc_total_count, 1),
        "enc_win_mse": total_enc_win_mse / denom,
        "enc_win_acc": enc_win_correct / max(enc_win_count, 1),
        "per_class_acc": per_class_acc,
        "per_class_total": dict(zip(NEXT_BALL_OUTCOME_LABELS, per_class_total)),
    }


def _save_checkpoint(
    path: Path,
    model: InningsEncoderDecoder,
    cfg: ModelConfig,
    vocab: MatchVocab,
    form_index: PlayerFormIndex,
    win_loss_weight: float,
    enc_loss_weight: float,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "vocab": vocab.to_dict(),
            "form_index": form_index.to_dict(),
            "win_loss_weight": win_loss_weight,
            "enc_loss_weight": enc_loss_weight,
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": model.encoder.state_dict(),
            "decoder_state_dict": model.decoder.state_dict(),
            "metrics": {k: v for k, v in metrics.items() if isinstance(v, float)},
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_suite = load_filtered_matches(args.train_data)
    if args.val_frac > 0.0:
        fit_matches, val_matches = split_matches_random(
            train_suite, train_frac=1.0 - args.val_frac, seed=args.seed
        )
    else:
        fit_matches, val_matches = train_suite, []

    # Build vocab and player form strictly from fit_matches (never from val/test).
    vocab = MatchVocab.build(fit_matches)
    form_index = PlayerFormIndex.build(fit_matches)

    train_ds = InningsChaseDataset(fit_matches, vocab, form_index=form_index)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_innings_pair_batch,
    )

    val_loader: DataLoader | None = None
    if val_matches:
        val_ds = InningsChaseDataset(val_matches, vocab, form_index=form_index)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_innings_pair_batch,
        )

    cfg = ModelConfig(
        num_players=len(vocab.player_to_id),
        num_teams=len(vocab.team_to_id),
        num_venues=len(vocab.venue_to_id),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    model = InningsEncoderDecoder(
        cfg,
        win_loss_weight=args.win_loss_weight,
        enc_loss_weight=args.enc_loss_weight,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1
    )

    val_count = len(val_loader.dataset) if val_loader is not None else 0
    print(
        f"Training suite: fit={len(train_ds)}, internal_val={val_count} matches | "
        f"params={total_params:,} | vocab: players={cfg.num_players}, teams={cfg.num_teams}, "
        f"venues={cfg.num_venues} | device={device}"
    )

    best_val_loss = float("inf")
    epochs_no_improve = 0
    last_metrics: dict[str, Any] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_sum = 0.0
        steps = 0

        for raw_batch in train_loader:
            batch = move_batch_to_device(raw_batch, device)
            optimizer.zero_grad()
            outputs = model(batch)
            losses = model.compute_loss(outputs, batch)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += losses["loss"].item()
            steps += 1

        scheduler.step()
        train_loss = train_loss_sum / max(steps, 1)

        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, device)
            last_metrics = val_metrics
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | "
                f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
                f"inn1_mae={val_metrics['enc_total_mae']:.1f} | inn1_win={val_metrics['enc_win_acc']:.3f} | "
                f"7cls_acc={val_metrics['outcome_acc']:.3f} | "
                f"chase_mse={val_metrics['win_mse']:.4f} | chase_acc={val_metrics['win_acc']:.3f}"
            )
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                epochs_no_improve = 0
                _save_checkpoint(
                    args.checkpoint,
                    model,
                    cfg,
                    vocab,
                    form_index,
                    args.win_loss_weight,
                    args.enc_loss_weight,
                    val_metrics,
                )
            else:
                epochs_no_improve += 1
                if args.patience > 0 and epochs_no_improve >= args.patience:
                    print(f"Early stopping after {args.patience} epochs without val_loss improvement.")
                    break
        else:
            last_metrics = {"loss": train_loss}
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={train_loss:.4f}")

    if val_loader is None:
        _save_checkpoint(
            args.checkpoint,
            model,
            cfg,
            vocab,
            form_index,
            args.win_loss_weight,
            args.enc_loss_weight,
            last_metrics,
        )

    print(f"Saved checkpoint -> {args.checkpoint}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train full-match 1st-innings encoder + 2nd-innings cross-attention decoder."
    )
    parser.add_argument(
        "--train-data",
        type=Path,
        default=Path("data/train_matches.json"),
        help="Path to the 80%% training suite JSON (default: data/train_matches.json)",
    )
    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.1,
        help="Fraction of the training suite held out internally for checkpoint selection (0.0 to train on all).",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("data/encoder_decoder_checkpoint.pt")
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--win-loss-weight", type=float, default=2.0)
    parser.add_argument("--enc-loss-weight", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--enc-layers", type=int, default=2)
    parser.add_argument("--dec-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
