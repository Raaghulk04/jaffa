"""Convert historical innings into tensors shared by traces and simulations."""

from __future__ import annotations

from typing import Any

import torch

from dataset import NUM_NEXT_CONTINUOUS_FEATURES, MatchVocab, encode_innings_sequence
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
        "batter_ids": torch.cat([seq_tensors["batter_ids"][1:], torch.zeros(1, dtype=torch.long)])
        .unsqueeze(0)
        .to(device),
        "non_striker_ids": torch.cat(
            [seq_tensors["non_striker_ids"][1:], torch.zeros(1, dtype=torch.long)]
        )
        .unsqueeze(0)
        .to(device),
        "bowler_ids": torch.cat([seq_tensors["bowler_ids"][1:], torch.zeros(1, dtype=torch.long)])
        .unsqueeze(0)
        .to(device),
        "cont_features": torch.tensor(
            pre_ball_cont[1:] + [[0.0] * NUM_NEXT_CONTINUOUS_FEATURES],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .to(device),
    }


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
    enc_seq, _, enc_pre_ball, inn1_final = encode_innings_sequence(
        inns[0], 0, match["info"], vocab, match_id=match_id, form_index=form_index
    )
    dec_seq, _, dec_pre_ball, _ = encode_innings_sequence(
        inns[1], 1, match["info"], vocab, match_id=match_id, form_index=form_index
    )

    sb1 = _collect_scoreboard(inns[0])
    sb2 = _collect_scoreboard(inns[1])

    enc_b = {k: v.unsqueeze(0).to(device) for k, v in enc_seq.items()}
    enc_b["attention_mask"] = torch.ones(
        (1, enc_seq["batter_ids"].shape[0]), dtype=torch.bool, device=device
    )
    dec_b = {k: v.unsqueeze(0).to(device) for k, v in dec_seq.items()}
    dec_b["attention_mask"] = torch.ones(
        (1, dec_seq["batter_ids"].shape[0]), dtype=torch.bool, device=device
    )

    enc_nq = _build_next_query_batch(enc_seq, enc_pre_ball, device)
    dec_nq = _build_next_query_batch(dec_seq, dec_pre_ball, device)
    return enc_b, dec_b, enc_nq, dec_nq, sb1, sb2, inn1_final
