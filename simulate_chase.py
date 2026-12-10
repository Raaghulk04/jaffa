"""Command-line formatting for Jaffa traces and batched simulations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from encoder import InningsEncoderDecoder
from dataset import MatchVocab
from player_stats import PlayerFormIndex
from inference import compute_trace, load_matches, load_model
from inference import run_simulation as simulate_match


def _load_model_and_match(
    checkpoint_path: Path, matches_path: Path, match_id: str | None,
    index: int, device: torch.device,
) -> tuple[InningsEncoderDecoder, MatchVocab, PlayerFormIndex | None, dict[str, Any]]:
    """CLI convenience wrapper around independent model and match loaders."""
    model, vocab, form_index = load_model(checkpoint_path, device)
    matches = load_matches(matches_path)
    if match_id is None:
        match = matches[index]
    else:
        match = next((m for m in matches if str(m["match_id"]) == match_id), None)
        if match is None:
            raise ValueError(f"Match {match_id!r} not found in {matches_path}")
    return model, vocab, form_index, match


def print_trace(trace: dict[str, Any]) -> None:
    """Format a structured trace as the original over-by-over CLI report."""
    print(f"Match {trace['match_id']} ({trace['date']}) | {trace['venue']}")
    print(
        f"1st Inn: {trace['team1']} (Actual Total: {trace['actual_inn1']}) | "
        f"Chase: {trace['team2']} (Target: {trace['target_runs']} in {trace['target_balls']} balls)"
    )
    print(f"Actual Winner: {trace['actual_winner']} (chasing_win={trace['actual_chase_win']})")
    print("\n--- 1st Innings Projection & Win Probability ---")
    print(f"{'Over':>4} | {'Score':>7} | {'CurRR':>5} | {'ProjTotal':>9} | {'Bat1WinProb':>11}")
    print("-" * 48)
    seen1 = {row["over"]: row for row in trace["innings1"]}
    for over in sorted(seen1):
        row = seen1[over]
        score, wkts = row["score"], row["wickets"]
        print(
            f"{over + 1:>4} | {score:>3}/{wkts:<3} | {row['current_rr']:>5.2f} | "
            f"{row['projected_total']:>9.1f} | {row['batting_team_win_prob']*100:>10.1f}%"
        )
    print("\n--- 2nd Innings Chase Win Probability & Next-Ball Forecast ---")
    print(
        f"{'Over':>4} | {'Score':>7} | {'Need':>10} | {'ReqRR':>5} | {'WinProb':>7} | Next-Ball Probs (0 / 1 / 4 / 6+ / W)"
    )
    print("-" * 92)
    seen2 = {row["over"]: row for row in trace["innings2"]}
    for over in sorted(seen2):
        row = seen2[over]
        score, wkts = row["score"], row["wickets"]
        need, rem = row["runs_needed"], row["balls_remaining"]
        p = row["next_ball_probs"]
        print(
            f"{over + 1:>4} | {score:>3}/{wkts:<3} | {need:>3} off {rem:<3} | {row['required_rr']:>5.2f} | "
            f"{row['batting_team_win_prob']*100:>6.1f}% | "
            f"{p['0']:.2f} / {p['1']:.2f} / {p['4']:.2f} / {p['6+']:.2f} / {p['wicket']:.2f}"
        )


def run_trace(
    model: InningsEncoderDecoder, vocab: MatchVocab,
    form_index: PlayerFormIndex | None, match: dict[str, Any], device: torch.device,
) -> None:
    print_trace(compute_trace(model, vocab, form_index, match, device))


def print_simulation(result: dict[str, Any]) -> None:
    """Format simulation data without coupling inference to console output."""
    n = result["num_sims"]
    wins_team2 = round(result["team2_win_prob"] * n)
    print(
        f"Match {result['match_id']} ({result['date']}) | "
        f"{result['team1']} vs {result['team2']} @ {result['venue']}"
    )
    print(result["description"])
    print(
        f"Monte Carlo ({n} batched rollouts in {result['elapsed_sec']:.2f}s): "
        f"{result['team2']} win rate = {wins_team2 / n * 100:.1f}% "
        f"({result['team1']} = {(n - wins_team2) / n * 100:.1f}%) | "
        f"mean 1st inn = {sum(result['inn1_scores'])/n:.1f} (actual {result['actual_inn1']}) | "
        f"mean 2nd inn = {sum(result['inn2_scores'])/n:.1f} | "
        f"avg extras/sim = {result['avg_extras']:.1f} | actual winner = {result['actual_winner']}"
    )


def run_simulation(
    model: InningsEncoderDecoder, vocab: MatchVocab,
    form_index: PlayerFormIndex | None, match: dict[str, Any],
    from_innings: int, from_over: int, num_sims: int, seed: int, device: torch.device,
) -> dict[str, Any]:
    result = simulate_match(
        model, vocab, form_index, match, from_innings, from_over, num_sims, seed, device
    )
    print_simulation(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace live 1st & 2nd innings win probability or simulate from Ball 1 / Chase."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("data/encoder_decoder_checkpoint.pt"))
    parser.add_argument("--matches", type=Path, default=Path("data/test_matches.json"))
    parser.add_argument("--match-id", type=str, default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--mode", choices=("trace", "simulate"), default="trace")
    parser.add_argument("--from-innings", type=int, choices=(1, 2), default=2)
    parser.add_argument("--from-over", type=int, default=6)
    parser.add_argument("--num-sims", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, form_index, match = _load_model_and_match(
        args.checkpoint, args.matches, args.match_id, args.index, device
    )

    if args.mode == "trace":
        run_trace(model, vocab, form_index, match, device)
    else:
        run_simulation(
            model,
            vocab,
            form_index,
            match,
            args.from_innings,
            args.from_over,
            args.num_sims,
            args.seed,
            device,
        )


if __name__ == "__main__":
    main()
