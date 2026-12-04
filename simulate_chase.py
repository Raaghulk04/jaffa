"""Full-match live win-probability trace and realistic Monte Carlo chase simulator."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from dataset import (
    EXTRA_TYPE_TO_ID,
    NUM_NEXT_CONTINUOUS_FEATURES,
    WICKET_KIND_TO_ID,
    MatchVocab,
    compute_chase_state_vector,
    encode_innings_sequence,
    is_in_powerplay,
    is_post_impact_rule,
    load_filtered_matches,
    overs_to_balls,
    resolve_team_win_label,
)
from encoder import InningsEncoderDecoder, ModelConfig
from player_stats import PlayerFormIndex

OUTCOME_RUNS_MAP = (0, 1, 2, 3, 4, 6, 0)
WIDE_PROB = 0.033
NOBALL_PROB = 0.004


def _load_model_and_match(
    checkpoint_path: Path,
    matches_path: Path,
    match_id: str | None,
    index: int,
    device: torch.device,
) -> tuple[InningsEncoderDecoder, MatchVocab, PlayerFormIndex | None, dict[str, Any]]:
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

    matches = [
        m
        for m in load_filtered_matches(matches_path)
        if len([i for i in m.get("innings", []) if not i.get("super_over", False)]) >= 2
    ]
    if not matches:
        raise ValueError(f"No 2-innings matches found in {matches_path}")

    if match_id is not None:
        matched = [m for m in matches if m["match_id"] == match_id]
        if not matched:
            raise ValueError(f"Match ID {match_id!r} not found in {matches_path}")
        match = matched[0]
    else:
        match = matches[index]

    return model, vocab, form_index, match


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


def _build_single_match_tensors(
    match: dict[str, Any],
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    device: torch.device,
) -> tuple[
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
    enc_seq, _, _, inn1_final = encode_innings_sequence(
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

    next_query = {
        "batter_ids": torch.cat([dec_seq["batter_ids"][1:], torch.zeros(1, dtype=torch.long)])
        .unsqueeze(0)
        .to(device),
        "non_striker_ids": torch.cat(
            [dec_seq["non_striker_ids"][1:], torch.zeros(1, dtype=torch.long)]
        )
        .unsqueeze(0)
        .to(device),
        "bowler_ids": torch.cat([dec_seq["bowler_ids"][1:], torch.zeros(1, dtype=torch.long)])
        .unsqueeze(0)
        .to(device),
        "cont_features": torch.tensor(
            dec_pre_ball[1:] + [[0.0] * NUM_NEXT_CONTINUOUS_FEATURES],
            dtype=torch.float32,
        )
        .unsqueeze(0)
        .to(device),
    }

    return enc_b, dec_b, next_query, sb1, sb2, inn1_final


def run_trace(
    model: InningsEncoderDecoder,
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    match: dict[str, Any],
    device: torch.device,
) -> None:
    """Print over-by-over 1st-innings projections and 2nd-innings live win probability."""
    info = match["info"]
    inns = [i for i in match["innings"] if not i.get("super_over", False)]
    target_runs = int(inns[1].get("target", {}).get("runs", 0))
    target_balls = overs_to_balls(inns[1].get("target", {}).get("overs", 20))
    actual_chase_win = resolve_team_win_label(match, inns[1]["team"])

    enc_b, dec_b, next_query, sb1, sb2, inn1_final = _build_single_match_tensors(
        match, vocab, form_index, device
    )
    batch = {"enc": enc_b, "dec": dec_b, "next_query": next_query}

    with torch.no_grad():
        out = model(batch)
        enc_proj = (out["enc_proj_total"][0].cpu() * 250.0).tolist()
        enc_win_probs = out["enc_win_prob"][0].cpu().tolist()
        win_probs = out["win_prob"][0].cpu().tolist()
        next_probs = torch.softmax(out["outcome_logits"][0], dim=-1).cpu()

    winner = info.get("outcome", {}).get(
        "winner", info.get("outcome", {}).get("result", "unknown")
    )
    print(f"Match {match['match_id']} ({info['date']}) | {info['venue']}")
    print(f"1st Inn: {inns[0]['team']} (Actual Total: {inn1_final}) | Chase: {inns[1]['team']} (Target: {target_runs} in {target_balls} balls)")
    print(f"Actual Winner: {winner} (chasing_win={actual_chase_win})")

    print("\n--- 1st Innings Projection & Win Probability ---")
    print(f"{'Over':>4} | {'Score':>7} | {'CurRR':>5} | {'ProjTotal':>9} | {'Bat1WinProb':>11}")
    print("-" * 48)
    seen1: dict[int, int] = {}
    for idx, (over_num, _, _, _) in enumerate(sb1):
        seen1[over_num] = idx
    for over_num in sorted(seen1):
        t = seen1[over_num]
        _, score, wkts, legal_balls = sb1[t]
        cur_rr = score * 6.0 / max(legal_balls, 1)
        print(
            f"{over_num + 1:>4} | {score:>3}/{wkts:<3} | {cur_rr:>5.2f} | {enc_proj[t]:>9.1f} | {enc_win_probs[t]*100:>10.1f}%"
        )

    print("\n--- 2nd Innings Chase Win Probability & Next-Ball Forecast ---")
    print(f"{'Over':>4} | {'Score':>7} | {'Need':>10} | {'ReqRR':>5} | {'WinProb':>7} | Next-Ball Probs (0 / 1 / 4 / 6+ / W)")
    print("-" * 92)
    seen2: dict[int, int] = {}
    for idx, (over_num, _, _, _) in enumerate(sb2):
        seen2[over_num] = idx
    for over_num in sorted(seen2):
        t = seen2[over_num]
        _, score, wkts, legal_balls = sb2[t]
        need = max(target_runs - score, 0)
        rem = max(target_balls - legal_balls, 0)
        req_rr = (need * 6.0 / rem) if (rem > 0 and need > 0) else 0.0
        p = next_probs[t]
        print(
            f"{over_num + 1:>4} | {score:>3}/{wkts:<3} | {need:>3} off {rem:<3} | {req_rr:>5.2f} | "
            f"{win_probs[t]*100:>6.1f}% | "
            f"{p[0]:.2f} / {p[1]:.2f} / {p[4]:.2f} / {p[5]:.2f} / {p[6]:.2f}"
        )


def _select_phase_bowler(
    over_num: int,
    prev_bowler: str | None,
    candidate_bowlers: list[str],
    bowler_balls_used: dict[str, int],
    max_balls_per_bowler: int,
    form_index: PlayerFormIndex | None,
    match_date: str,
    match_id: str,
) -> str:
    """Pick an eligible bowler (respecting 4-over quota and no consecutive overs) weighted by phase."""
    phase_idx = 0 if over_num < 6 else (1 if over_num < 15 else 2)
    eligible = [
        b
        for b in candidate_bowlers
        if b != prev_bowler and bowler_balls_used[b] < max_balls_per_bowler
    ]
    if not eligible:
        eligible = [b for b in candidate_bowlers if b != prev_bowler] or candidate_bowlers

    def score_bowler(b: str) -> tuple[float, int]:
        if form_index is not None:
            prof = form_index.get_bowler_phase_profile(b, match_date, match_id)
            phase_score = prof[phase_idx]
        else:
            phase_score = 0.33
        # Slight preference for bowlers with remaining quota so overs distribute realistically
        return (phase_score, -bowler_balls_used[b])

    return max(eligible, key=score_bowler)


def run_simulation(
    model: InningsEncoderDecoder,
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    match: dict[str, Any],
    from_over: int,
    num_sims: int,
    seed: int,
    device: torch.device,
) -> None:
    """Autoregressively simulate the rest of a chase with bowler limits, phase selection, extras, and impact sub."""
    rng = torch.Generator(device=device).manual_seed(seed)
    info = match["info"]
    match_id = match.get("match_id", "")
    match_date = info.get("date", "")
    inns = [i for i in match["innings"] if not i.get("super_over", False)]
    chasing_team = inns[1]["team"]
    defending_team = inns[0]["team"]
    target_info = inns[1].get("target", {})
    target_runs = int(target_info.get("runs", 0))
    target_overs = float(target_info.get("overs", 20))
    target_balls = overs_to_balls(target_overs)
    max_balls_per_bowler = max(6, math.ceil(target_overs / 5.0) * 6)
    powerplays = inns[1].get("powerplays", [])
    post_impact_flag = 1.0 if is_post_impact_rule(info) else 0.0

    toss = info.get("toss", {})
    toss_bat_first = 1.0 if (
        (chasing_team == toss.get("winner") and toss.get("decision") == "bat")
        or (chasing_team != toss.get("winner") and toss.get("decision") == "field")
    ) else 0.0

    enc_b, dec_b, _, _, sb2, _ = _build_single_match_tensors(
        match, vocab, form_index, device
    )

    # Roster & observed actors in the 2nd innings
    chasing_xi_names = list(info.get("players", {}).get(chasing_team, []))
    defending_xi_names = list(info.get("players", {}).get(defending_team, []))

    prefix_len = 0
    for idx, (ov_num, _, _, _) in enumerate(sb2):
        if ov_num < from_over:
            prefix_len = idx + 1
    prefix_len = max(prefix_len, 1)

    # Track real ball-by-ball names up to prefix_len
    prefix_batters_seen: set[str] = set()
    init_bowler_balls: dict[str, int] = defaultdict(int)
    observed_bowlers: list[str] = []
    init_striker_name = ""
    init_non_striker_name = ""
    init_last_bowler: str | None = None
    impact_used_already = False

    seen_count = 0
    for ov in inns[1]["overs"]:
        for d in ov["deliveries"]:
            if seen_count >= prefix_len:
                break
            prefix_batters_seen.add(d["batter"])
            prefix_batters_seen.add(d["non_striker"])
            init_striker_name = d["batter"]
            init_non_striker_name = d["non_striker"]
            b_name = d["bowler"]
            init_last_bowler = b_name
            if b_name not in observed_bowlers:
                observed_bowlers.append(b_name)
            ext = d.get("extras", {})
            if "wides" not in ext and "noballs" not in ext:
                init_bowler_balls[b_name] += 1
            for r in d.get("replacements", {}).get("match", []):
                if r.get("reason") == "impact_player" and r.get("team") == chasing_team:
                    impact_used_already = True
            seen_count += 1
        if seen_count >= prefix_len:
            break

    # Supplement candidate bowlers from later overs or bowling-experienced XI members
    for ov in inns[1]["overs"]:
        for d in ov["deliveries"]:
            if d["bowler"] not in observed_bowlers:
                observed_bowlers.append(d["bowler"])
    if len(observed_bowlers) < 5:
        for p in defending_xi_names:
            if p not in observed_bowlers:
                if form_index is None or form_index.get_player_summary(p, match_date, match_id)[4] > 0.1:
                    observed_bowlers.append(p)
    if not observed_bowlers:
        observed_bowlers = defending_xi_names[:5] or ["Unknown"]

    remaining_batters_base = [p for p in chasing_xi_names if p not in prefix_batters_seen]
    # Reserve the 12th player as an Impact Player sub if post-2023 and unused so far
    impact_sub_candidate: str | None = None
    if post_impact_flag > 0.5 and not impact_used_already and len(chasing_xi_names) > 11:
        impact_sub_candidate = remaining_batters_base.pop(-1) if remaining_batters_base else None

    with torch.no_grad():
        enc_out = model.encoder(enc_b)
        memory = enc_out["sequence_output"]
        enc_mask = enc_b["attention_mask"]

        init_dec = {k: v[:, :prefix_len] for k, v in dec_b.items()}
        init_dec_out = model.decoder(init_dec, memory=memory, enc_attention_mask=enc_mask)
        init_win_in = torch.cat(
            [init_dec_out["sequence_output"][:, -1, :], init_dec["chase_state"][:, -1, :]],
            dim=-1,
        )
        init_win_prob = float(torch.sigmoid(model.win_head(init_win_in)).item())

    init_over, init_score, init_wkts, init_legal_balls = sb2[prefix_len - 1]
    default_pair = (
        PlayerFormIndex.default_player_vector()[:4]
        + PlayerFormIndex.default_player_vector()[4:8]
    )

    wins = 0
    final_scores: list[int] = []
    sim_extras_total = 0

    with torch.no_grad():
        for _ in range(num_sims):
            cur_dec = {k: v[:, :prefix_len].clone() for k, v in dec_b.items()}
            score = init_score
            wkts = init_wkts
            legal_balls = init_legal_balls
            striker_name = init_striker_name
            non_striker_name = init_non_striker_name
            batter_queue = list(remaining_batters_base)
            bowler_balls = defaultdict(int, init_bowler_balls)
            prev_bowler = init_last_bowler
            current_over_bowler = init_last_bowler
            impact_available = impact_sub_candidate
            max_len = model.cfg.max_seq_len

            while (
                score < target_runs
                and wkts < 10
                and legal_balls < target_balls
                and cur_dec["batter_ids"].shape[1] < max_len
            ):
                next_over = legal_balls // 6
                ball_in_over_idx = legal_balls % 6
                next_ball_in_over = ball_in_over_idx + 1

                if ball_in_over_idx == 0 or current_over_bowler is None:
                    current_over_bowler = _select_phase_bowler(
                        over_num=next_over,
                        prev_bowler=prev_bowler,
                        candidate_bowlers=observed_bowlers,
                        bowler_balls_used=bowler_balls,
                        max_balls_per_bowler=max_balls_per_bowler,
                        form_index=form_index,
                        match_date=match_date,
                        match_id=match_id,
                    )
                    prev_bowler = current_over_bowler

                bowler_name = current_over_bowler
                pp_flag = 1.0 if is_in_powerplay(next_over, next_ball_in_over, powerplays) else 0.0

                pair_form = (
                    form_index.get_pair_form(striker_name, bowler_name, match_date, match_id)
                    if form_index is not None
                    else default_pair
                )

                dec_out = model.decoder(cur_dec, memory=memory, enc_attention_mask=enc_mask)
                last_h = dec_out["sequence_output"][:, -1:, :]
                nq = {
                    "batter_ids": torch.tensor(
                        [[vocab.encode_player(striker_name)]], dtype=torch.long, device=device
                    ),
                    "non_striker_ids": torch.tensor(
                        [[vocab.encode_player(non_striker_name)]], dtype=torch.long, device=device
                    ),
                    "bowler_ids": torch.tensor(
                        [[vocab.encode_player(bowler_name)]], dtype=torch.long, device=device
                    ),
                    "cont_features": torch.tensor(
                        [[[next_over / 20.0, next_ball_in_over / 6.0, pp_flag] + pair_form]],
                        dtype=torch.float32,
                        device=device,
                    ),
                }
                nq_vec = model._encode_next_query(nq)
                logits = model.outcome_head(torch.cat([last_h, nq_vec], dim=-1)).squeeze(1)
                probs = torch.softmax(logits, dim=-1)

                # Sample realistic wide/noball extras alongside model outcome distribution
                u_extra = float(torch.rand(1, generator=rng, device=device).item())
                batter_this_ball = striker_name
                non_striker_this_ball = non_striker_name
                is_impact_ball = 0.0

                if u_extra < WIDE_PROB:
                    extra_id = EXTRA_TYPE_TO_ID["wides"]
                    bat_runs = 0
                    ext_runs = 1
                    tot_runs = 1
                    is_wicket = 0.0
                    is_legal = False
                    sim_extras_total += 1
                elif u_extra < WIDE_PROB + NOBALL_PROB:
                    extra_id = EXTRA_TYPE_TO_ID["noballs"]
                    cls_id = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
                    bat_runs = OUTCOME_RUNS_MAP[cls_id]
                    ext_runs = 1
                    tot_runs = bat_runs + 1
                    is_wicket = 0.0
                    is_legal = False
                    sim_extras_total += 1
                else:
                    extra_id = EXTRA_TYPE_TO_ID["none"]
                    cls_id = int(torch.multinomial(probs, num_samples=1, generator=rng).item())
                    is_wicket = 1.0 if cls_id == 6 else 0.0
                    bat_runs = OUTCOME_RUNS_MAP[cls_id]
                    ext_runs = 0
                    tot_runs = bat_runs
                    is_legal = True

                score += tot_runs
                wkts += int(is_wicket)
                if is_legal:
                    legal_balls += 1
                    bowler_balls[bowler_name] += 1

                if is_wicket:
                    if wkts >= 5 and impact_available is not None:
                        striker_name = impact_available
                        impact_available = None
                        is_impact_ball = 1.0
                    elif batter_queue:
                        striker_name = batter_queue.pop(0)
                elif bat_runs % 2 == 1:
                    striker_name, non_striker_name = non_striker_name, striker_name

                if is_legal and legal_balls % 6 == 0:
                    striker_name, non_striker_name = non_striker_name, striker_name

                balls_rem = max(target_balls - legal_balls, 0)
                runs_need = max(target_runs - score, 0)
                new_cont = torch.tensor(
                    [[[
                        next_over / 20.0,
                        next_ball_in_over / 6.0,
                        bat_runs / 6.0,
                        ext_runs / 6.0,
                        tot_runs / 6.0,
                        is_wicket,
                        is_impact_ball,
                        score / 250.0,
                        wkts / 10.0,
                        balls_rem / 120.0,
                        target_runs / 250.0,
                        runs_need / 250.0,
                        pp_flag,
                        toss_bat_first,
                        post_impact_flag,
                    ] + pair_form]],
                    dtype=torch.float32,
                    device=device,
                )
                new_chase = torch.tensor(
                    [[compute_chase_state_vector(score, wkts, legal_balls, float(target_runs), target_balls)]],
                    dtype=torch.float32,
                    device=device,
                )

                append_long = {
                    "batter_ids": vocab.encode_player(batter_this_ball),
                    "non_striker_ids": vocab.encode_player(non_striker_this_ball),
                    "bowler_ids": vocab.encode_player(bowler_name),
                    "batting_team_ids": int(cur_dec["batting_team_ids"][0, 0].item()),
                    "bowling_team_ids": int(cur_dec["bowling_team_ids"][0, 0].item()),
                    "venue_ids": int(cur_dec["venue_ids"][0, 0].item()),
                    "innings_ids": 1,
                    "extra_type_ids": extra_id,
                    "wicket_kind_ids": WICKET_KIND_TO_ID["caught"] if is_wicket else WICKET_KIND_TO_ID["none"],
                }
                for k, val in append_long.items():
                    t_val = torch.tensor([[val]], dtype=torch.long, device=device)
                    cur_dec[k] = torch.cat([cur_dec[k], t_val], dim=1)
                cur_dec["cont_features"] = torch.cat([cur_dec["cont_features"], new_cont], dim=1)
                cur_dec["chase_state"] = torch.cat([cur_dec["chase_state"], new_chase], dim=1)
                cur_dec["attention_mask"] = torch.cat(
                    [cur_dec["attention_mask"], torch.ones((1, 1), dtype=torch.bool, device=device)],
                    dim=1,
                )

            if score >= target_runs:
                wins += 1
            final_scores.append(score)

    actual_winner = info.get("outcome", {}).get(
        "winner", info.get("outcome", {}).get("result", "unknown")
    )
    avg_score = sum(final_scores) / len(final_scores)
    print(f"Match {match['match_id']} ({info['date']}) | {defending_team} vs {chasing_team} (Target: {target_runs})")
    print(f"Simulated from end of over {init_over + 1} ({init_score}/{init_wkts} in {init_legal_balls} balls)")
    print(f"Direct win_head prob at checkpoint: {init_win_prob * 100:.1f}%")
    print(
        f"Monte Carlo ({num_sims} rollouts): {chasing_team} win rate = {wins / num_sims * 100:.1f}% | "
        f"mean final score = {avg_score:.1f} | avg extras/sim = {sim_extras_total / num_sims:.1f} | "
        f"actual winner = {actual_winner}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace live 1st & 2nd innings win probability or simulate a chase."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("data/encoder_decoder_checkpoint.pt"))
    parser.add_argument("--matches", type=Path, default=Path("data/test_matches.json"))
    parser.add_argument("--match-id", type=str, default=None)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--mode", choices=("trace", "simulate"), default="trace")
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
        run_simulation(model, vocab, form_index, match, args.from_over, args.num_sims, args.seed, device)


if __name__ == "__main__":
    main()
