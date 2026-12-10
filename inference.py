"""Load inference resources and return predictions as Python data."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import torch

from dataset import (
    NEXT_BALL_OUTCOME_LABELS,
    MatchVocab,
    load_filtered_matches,
    overs_to_balls,
    resolve_team_win_label,
)
from encoder import InningsEncoderDecoder, ModelConfig
from match_tensors import build_match_tensors
from player_stats import PlayerFormIndex
from simulation import run_simulation  # Preserve the existing inference import.


def load_model(
    checkpoint_path: Path, device: str | torch.device = "cpu",
) -> tuple[InningsEncoderDecoder, MatchVocab, PlayerFormIndex | None]:
    """Restore the model, vocabulary, and player stats from a checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    device = torch.device(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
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
    model.eval()
    return model, vocab, form_index


def _regular_innings(match: dict[str, Any]) -> list[dict[str, Any]]:
    return [inn for inn in match.get("innings", []) if not inn.get("super_over", False)]


def load_matches(path: Path) -> list[dict[str, Any]]:
    """Load two-innings matches from the CLI's JSON file."""
    matches = [m for m in load_filtered_matches(path) if len(_regular_innings(m)) >= 2]
    if not matches:
        raise ValueError(f"No two-innings matches found in {path}")
    return matches


def load_match_index(database_path: Path) -> dict[str, dict[str, Any]]:
    """Load SQLite match metadata, leaving delivery data on disk."""
    database_path = Path(database_path).resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"Match database not found: {database_path}")
    with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT match_id, date, season, venue, team1, team2, "
            "post_impact_rule, winner FROM matches ORDER BY date, match_id"
        ).fetchall()
    if not rows:
        raise ValueError(f"No matches found in {database_path}")
    return {str(row["match_id"]): dict(row) for row in rows}


def load_match(database_path: Path, match_id: str) -> dict[str, Any]:
    """Fetch one two-innings match from SQLite."""
    database_path = Path(database_path).resolve()
    with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute(
            "SELECT match_json FROM matches WHERE match_id = ?", (match_id,)
        ).fetchone()
    if row is None:
        raise KeyError(f"Match {match_id!r} not found")
    match = json.loads(row[0])
    if len(_regular_innings(match)) < 2:
        raise ValueError(f"Match {match_id!r} needs two regular innings")
    return match


@torch.inference_mode()
def compute_trace(
    model: InningsEncoderDecoder,
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    match: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Predict both innings using historical next-player context.

    Overs start at 0; deliveries start at 1. Win probabilities refer to the
    batting team. The final next-player query is marked as a placeholder.
    """
    info = match["info"]
    inns = _regular_innings(match)
    enc_b, dec_b, enc_nq, dec_nq, sb1, sb2, inn1_final = build_match_tensors(
        match, vocab, form_index, device
    )
    target_runs = int(inns[1].get("target", {}).get("runs", inn1_final + 1))
    target_balls = overs_to_balls(inns[1].get("target", {}).get("overs", 20))
    out = model({
        "enc": enc_b, "dec": dec_b,
        "enc_next_query": enc_nq, "next_query": dec_nq,
    })
    enc_proj = (out["enc_proj_total"][0].cpu() * 250.0).tolist()
    enc_probs = out["enc_win_prob"][0].cpu().tolist()
    win_probs = out["win_prob"][0].cpu().tolist()
    next_probs = torch.softmax(out["outcome_logits"][0], dim=-1).cpu().tolist()
    innings1 = []
    for idx, (over, score, wkts, legal_balls) in enumerate(sb1):
        innings1.append({
            "innings": 1, "delivery_index": idx + 1, "over": over,
            "score": score, "wickets": wkts, "legal_balls": legal_balls,
            "current_rr": score * 6.0 / max(legal_balls, 1),
            "projected_total": enc_proj[idx], "batting_team_win_prob": enc_probs[idx],
        })
    innings2 = []
    for idx, (over, score, wkts, legal_balls) in enumerate(sb2):
        need = max(target_runs - score, 0)
        rem = max(target_balls - legal_balls, 0)
        innings2.append({
            "innings": 2, "delivery_index": idx + 1, "over": over,
            "score": score, "wickets": wkts, "legal_balls": legal_balls,
            "runs_needed": need, "balls_remaining": rem,
            "required_rr": need * 6.0 / rem if rem > 0 and need > 0 else 0.0,
            "batting_team_win_prob": win_probs[idx],
            "next_ball_probs": dict(zip(NEXT_BALL_OUTCOME_LABELS, next_probs[idx])),
            "next_ball_query_known": idx < len(sb2) - 1,
        })
    return {
        "match_id": str(match["match_id"]), "date": info["date"],
        "venue": info.get("venue", "unknown"),
        "team1": inns[0]["team"], "team2": inns[1]["team"],
        "actual_inn1": inn1_final, "target_runs": target_runs, "target_balls": target_balls,
        "actual_winner": info.get("outcome", {}).get(
            "winner", info.get("outcome", {}).get("result", "unknown")
        ),
        "actual_chase_win": resolve_team_win_label(match, inns[1]["team"]),
        "innings1": innings1, "innings2": innings2,
    }
