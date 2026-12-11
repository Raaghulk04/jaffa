"""Convert historical innings into tensors shared by traces and simulations."""

from __future__ import annotations

from typing import Any

import torch

from dataset import (
    NUM_CHASE_STATE_FEATURES, NUM_CONTINUOUS_FEATURES, NUM_NEXT_CONTINUOUS_FEATURES,
    MatchVocab, encode_innings_sequence,
)
from player_stats import PlayerFormIndex


def _collect_scoreboard(inn: dict[str, Any]) -> list[tuple[int, int, int, int]]:
    scoreboard: list[tuple[int, int, int, int]] = []
    cum_score = 0
    cum_wickets = 0
    legal_balls = 0
    for ov in inn.get("overs", []):
        over_num = int(ov["over"])
        for d in ov.get("deliveries", []):
            cum_score += int(d["runs"]["total"])
            if d.get("wickets"):
                cum_wickets += 1
            ext = d.get("extras", {})
            if "wides" not in ext and "noballs" not in ext:
                legal_balls += 1
            scoreboard.append((over_num, cum_score, cum_wickets, legal_balls))
    return scoreboard


def _build_next_query_batch(
    seq_tensors: dict[str, torch.Tensor],
    pre_ball_cont: list[list[float]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {
        "batter_ids": torch.cat([seq_tensors["batter_ids"][1:], seq_tensors["batter_ids"].new_zeros(1)])
        .unsqueeze(0)
        .to(device),
        "non_striker_ids": torch.cat(
            [seq_tensors["non_striker_ids"][1:], seq_tensors["non_striker_ids"].new_zeros(1)]
        )
        .unsqueeze(0)
        .to(device),
        "bowler_ids": torch.cat([seq_tensors["bowler_ids"][1:], seq_tensors["bowler_ids"].new_zeros(1)])
        .unsqueeze(0)
        .to(device),
        "cont_features": torch.tensor(
            pre_ball_cont[1:] + [[0.0] * NUM_NEXT_CONTINUOUS_FEATURES],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .to(device),
    }


def build_innings_tensors(inn, innings_index, info, vocab, match_id, form_index, device):
    """Encode one retained innings; an empty prefix also has valid tensor shapes."""
    seq, _, pre_ball, total = encode_innings_sequence(
        inn, innings_index, info, vocab, match_id=match_id, form_index=form_index,
    )
    seq["cont_features"] = seq["cont_features"].reshape(-1, NUM_CONTINUOUS_FEATURES)
    seq["chase_state"] = seq["chase_state"].reshape(-1, NUM_CHASE_STATE_FEATURES)
    batch = {k: v.unsqueeze(0).to(device) for k, v in seq.items()}
    batch["attention_mask"] = torch.ones((1, len(pre_ball)), dtype=torch.bool, device=device)
    return batch, pre_ball, _collect_scoreboard(inn), total


def build_match_tensors(
    match: dict[str, Any],
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    device: torch.device,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int]],
    int,
]:
    """Encode 1st and 2nd innings and collect per-ball scoreboard tuples."""
    inns = [i for i in match["innings"] if not i.get("super_over", False)]
    match_id = match.get("match_id", "")
    enc_b, enc_pre_ball, sb1, inn1_final = build_innings_tensors(
        inns[0], 0, match["info"], vocab, match_id, form_index, device,
    )
    dec_b, dec_pre_ball, sb2, _ = build_innings_tensors(
        inns[1], 1, match["info"], vocab, match_id, form_index, device,
    )

    enc_seq = {k: v[0] for k, v in enc_b.items() if k != "attention_mask"}
    dec_seq = {k: v[0] for k, v in dec_b.items() if k != "attention_mask"}
    enc_nq = _build_next_query_batch(enc_seq, enc_pre_ball, device)
    dec_nq = _build_next_query_batch(dec_seq, dec_pre_ball, device)
    return enc_b, dec_b, enc_nq, dec_nq, sb1, sb2, inn1_final
