"""Full-match live win-probability trace and batched Ball-1 to Chase simulator."""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import torch

from dataset import (
    EXTRA_TYPE_TO_ID,
    NUM_CHASE_STATE_FEATURES,
    NUM_CONTINUOUS_FEATURES,
    NUM_NEXT_CONTINUOUS_FEATURES,
    PRIOR_INN1_POST_IMPACT,
    PRIOR_INN1_PRE_IMPACT,
    SEQ_LONG_KEYS,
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


def _build_single_match_tensors(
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

    enc_b, dec_b, enc_nq, dec_nq, sb1, sb2, inn1_final = _build_single_match_tensors(
        match, vocab, form_index, device
    )
    batch = {
        "enc": enc_b,
        "dec": dec_b,
        "enc_next_query": enc_nq,
        "next_query": dec_nq,
    }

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
    print(
        f"1st Inn: {inns[0]['team']} (Actual Total: {inn1_final}) | "
        f"Chase: {inns[1]['team']} (Target: {target_runs} in {target_balls} balls)"
    )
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
    print(
        f"{'Over':>4} | {'Score':>7} | {'Need':>10} | {'ReqRR':>5} | {'WinProb':>7} | Next-Ball Probs (0 / 1 / 4 / 6+ / W)"
    )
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
    """Pick an eligible bowler (4-over quota + no consecutive overs) weighted by phase."""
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
        return (phase_score, -bowler_balls_used[b])

    return max(eligible, key=score_bowler)


def _empty_seq_batch(device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        k: torch.zeros((1, 0), dtype=torch.long, device=device) for k in SEQ_LONG_KEYS
    }
    out["cont_features"] = torch.zeros(
        (1, 0, NUM_CONTINUOUS_FEATURES), dtype=torch.float32, device=device
    )
    out["chase_state"] = torch.zeros(
        (1, 0, NUM_CHASE_STATE_FEATURES), dtype=torch.float32, device=device
    )
    out["attention_mask"] = torch.zeros((1, 0), dtype=torch.bool, device=device)
    return out


def _prepare_innings_prefix(
    inn: dict[str, Any],
    seq_b: dict[str, torch.Tensor],
    sb: list[tuple[int, int, int, int]],
    batting_xi: list[str],
    defending_xi: list[str],
    from_over: int,
    form_index: PlayerFormIndex | None,
    match_date: str,
    match_id: str,
    post_impact: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Extract prefix tensors and exact cricket state at the end of `from_over`."""
    prefix_len = 0
    if from_over > 0:
        for idx, (ov_num, _, _, _) in enumerate(sb):
            if ov_num < from_over:
                prefix_len = idx + 1

    observed_bowlers: list[str] = []
    for ov in inn.get("overs", []):
        for d in ov.get("deliveries", []):
            if d["bowler"] not in observed_bowlers:
                observed_bowlers.append(d["bowler"])
    if len(observed_bowlers) < 5:
        for p in defending_xi:
            if p not in observed_bowlers:
                if (
                    form_index is None
                    or form_index.get_player_summary(p, match_date, match_id)[4] > 0.1
                ):
                    observed_bowlers.append(p)
    if not observed_bowlers:
        observed_bowlers = defending_xi[:5] or ["Unknown"]

    prefix_batters_seen: set[str] = set()
    bowler_balls: dict[str, int] = defaultdict(int)
    striker_name = batting_xi[0] if batting_xi else "Unknown"
    non_striker_name = batting_xi[1] if len(batting_xi) > 1 else striker_name
    last_bowler: str | None = None
    impact_used = False
    recent_runs: deque[int] = deque(maxlen=12)
    recent_wkts: deque[int] = deque(maxlen=12)

    if prefix_len > 0:
        seen_count = 0
        for ov in inn.get("overs", []):
            for d in ov.get("deliveries", []):
                if seen_count >= prefix_len:
                    break
                prefix_batters_seen.add(d["batter"])
                prefix_batters_seen.add(d["non_striker"])
                striker_name = d["batter"]
                non_striker_name = d["non_striker"]
                last_bowler = d["bowler"]
                ext = d.get("extras", {})
                if "wides" not in ext and "noballs" not in ext:
                    bowler_balls[last_bowler] += 1
                recent_runs.append(int(d.get("runs", {}).get("total", 0)))
                recent_wkts.append(1 if d.get("wickets") else 0)
                for r in d.get("replacements", {}).get("match", []):
                    if r.get("reason") == "impact_player" and r.get("team") == inn["team"]:
                        impact_used = True
                seen_count += 1
            if seen_count >= prefix_len:
                break

        cur_seq = {k: v[:, :prefix_len].clone() for k, v in seq_b.items()}
        init_over, init_score, init_wkts, init_legal_balls = sb[prefix_len - 1]
        current_over_bowler = None if init_legal_balls % 6 == 0 else last_bowler
    else:
        prefix_batters_seen.update([striker_name, non_striker_name])
        cur_seq = _empty_seq_batch(device)
        init_over, init_score, init_wkts, init_legal_balls = 0, 0, 0, 0
        current_over_bowler = None

    remaining_batters = [p for p in batting_xi if p not in prefix_batters_seen]
    impact_sub_candidate: str | None = None
    if post_impact and not impact_used and len(batting_xi) > 11 and remaining_batters:
        impact_sub_candidate = remaining_batters.pop(-1)

    return {
        "cur_seq": cur_seq,
        "prefix_len": prefix_len,
        "init_over": init_over,
        "score": init_score,
        "wkts": init_wkts,
        "legal_balls": init_legal_balls,
        "striker": striker_name,
        "non_striker": non_striker_name,
        "batter_queue": remaining_batters,
        "bowler_balls": bowler_balls,
        "observed_bowlers": observed_bowlers,
        "prev_bowler": last_bowler,
        "current_over_bowler": current_over_bowler,
        "impact_candidate": impact_sub_candidate,
        "recent_runs": recent_runs,
        "recent_wkts": recent_wkts,
    }


def _rollout_innings_batched(
    model: InningsEncoderDecoder,
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    state: dict[str, Any],
    num_sims: int,
    innings_idx: int,
    bat_team_id: int,
    bowl_team_id: int,
    venue_id: int,
    venue_par_norm: float,
    toss_bat_first: float,
    post_impact_flag: float,
    powerplays: list[dict[str, Any]],
    target_runs_list: list[int],
    target_balls: int,
    max_balls_per_bowler: int,
    match_date: str,
    match_id: str,
    rng: torch.Generator,
    device: torch.device,
    memory: torch.Tensor | None = None,
    enc_mask: torch.Tensor | None = None,
) -> tuple[list[int], list[int], dict[str, torch.Tensor]]:
    """Autoregressively simulate `num_sims` innings in parallel as one tensor batch."""
    cur_seq = {
        k: v.expand(num_sims, *([-1] * (v.ndim - 1))).clone()
        for k, v in state["cur_seq"].items()
    }
    scores = [int(state["score"])] * num_sims
    wkts = [int(state["wkts"])] * num_sims
    legal_balls = [int(state["legal_balls"])] * num_sims
    strikers = [state["striker"]] * num_sims
    non_strikers = [state["non_striker"]] * num_sims
    batter_queues = [list(state["batter_queue"]) for _ in range(num_sims)]
    bowler_balls_list = [defaultdict(int, state["bowler_balls"]) for _ in range(num_sims)]
    observed_bowlers = state["observed_bowlers"]
    prev_bowlers: list[str | None] = [state["prev_bowler"]] * num_sims
    cur_over_bowlers: list[str | None] = [state["current_over_bowler"]] * num_sims
    impact_avail: list[str | None] = [state["impact_candidate"]] * num_sims
    recent_runs_list = [deque(state["recent_runs"], maxlen=12) for _ in range(num_sims)]
    recent_wkts_list = [deque(state["recent_wkts"], maxlen=12) for _ in range(num_sims)]
    extras_counts = [0] * num_sims

    active = [
        (target_runs_list[i] <= 0 or scores[i] < target_runs_list[i])
        and wkts[i] < 10
        and legal_balls[i] < target_balls
        for i in range(num_sims)
    ]

    max_len = model.cfg.max_seq_len
    dv = PlayerFormIndex.default_player_vector()
    default_pair = dv[:4] + dv[4:8] + PlayerFormIndex.default_h2h_vector()
    outcome_head = model.enc_outcome_head if innings_idx == 0 else model.outcome_head

    # Pre-cache static lookup tables for fast per-step construction
    player_pair_cache: dict[tuple[str, str], list[float]] = {}

    def get_pair(bat: str, bowl: str) -> list[float]:
        if form_index is None:
            return default_pair
        key = (bat, bowl)
        val = player_pair_cache.get(key)
        if val is None:
            val = form_index.get_pair_form(bat, bowl, match_date, match_id)
            player_pair_cache[key] = val
        return val

    while any(active) and cur_seq["batter_ids"].shape[1] < max_len:
        if cur_seq["batter_ids"].shape[1] == 0:
            last_h = torch.zeros((num_sims, 1, model.cfg.d_model), device=device)
        elif innings_idx == 0:
            enc_out = model.encoder(cur_seq)
            last_h = enc_out["sequence_output"][:, -1:, :]
        else:
            dec_out = model.decoder(cur_seq, memory=memory, enc_attention_mask=enc_mask)
            last_h = dec_out["sequence_output"][:, -1:, :]

        nq_bat: list[int] = []
        nq_ns: list[int] = []
        nq_bowl: list[int] = []
        nq_cont: list[list[float]] = []

        step_overs: list[int] = [0] * num_sims
        step_ball_in_ov: list[int] = [1] * num_sims
        step_pp: list[float] = [0.0] * num_sims
        step_bowlers: list[str] = ["Unknown"] * num_sims
        step_pairs: list[list[float]] = [default_pair] * num_sims

        for i in range(num_sims):
            if not active[i]:
                nq_bat.append(0)
                nq_ns.append(0)
                nq_bowl.append(0)
                nq_cont.append([0.0] * NUM_NEXT_CONTINUOUS_FEATURES)
                continue

            next_ov = legal_balls[i] // 6
            b_idx = legal_balls[i] % 6
            next_b_in_ov = b_idx + 1
            if b_idx == 0 or cur_over_bowlers[i] is None:
                cur_over_bowlers[i] = _select_phase_bowler(
                    over_num=next_ov,
                    prev_bowler=prev_bowlers[i],
                    candidate_bowlers=observed_bowlers,
                    bowler_balls_used=bowler_balls_list[i],
                    max_balls_per_bowler=max_balls_per_bowler,
                    form_index=form_index,
                    match_date=match_date,
                    match_id=match_id,
                )
                prev_bowlers[i] = cur_over_bowlers[i]

            bowler_name = cur_over_bowlers[i] or "Unknown"
            pp_flag = 1.0 if is_in_powerplay(next_ov, next_b_in_ov, powerplays) else 0.0
            pair_form = get_pair(strikers[i], bowler_name)

            step_overs[i] = next_ov
            step_ball_in_ov[i] = next_b_in_ov
            step_pp[i] = pp_flag
            step_bowlers[i] = bowler_name
            step_pairs[i] = pair_form

            nq_bat.append(vocab.encode_player(strikers[i]))
            nq_ns.append(vocab.encode_player(non_strikers[i]))
            nq_bowl.append(vocab.encode_player(bowler_name))
            nq_cont.append([next_ov / 20.0, next_b_in_ov / 6.0, pp_flag] + pair_form)

        nq = {
            "batter_ids": torch.tensor(nq_bat, dtype=torch.long, device=device).unsqueeze(1),
            "non_striker_ids": torch.tensor(nq_ns, dtype=torch.long, device=device).unsqueeze(1),
            "bowler_ids": torch.tensor(nq_bowl, dtype=torch.long, device=device).unsqueeze(1),
            "cont_features": torch.tensor(nq_cont, dtype=torch.float32, device=device).unsqueeze(1),
        }
        nq_vec = model._encode_next_query(nq)
        logits = outcome_head(torch.cat([last_h, nq_vec], dim=-1)).squeeze(1)
        probs = torch.softmax(logits, dim=-1)

        cls_ids = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(1).tolist()
        u_extras = torch.rand(num_sims, generator=rng, device=device).tolist()

        append_long_rows: dict[str, list[int]] = {k: [] for k in SEQ_LONG_KEYS}
        append_cont_rows: list[list[float]] = []
        append_chase_rows: list[list[float]] = []
        append_mask_rows: list[bool] = []

        for i in range(num_sims):
            if not active[i]:
                for k in SEQ_LONG_KEYS:
                    append_long_rows[k].append(0)
                append_cont_rows.append([0.0] * NUM_CONTINUOUS_FEATURES)
                append_chase_rows.append([0.0] * NUM_CHASE_STATE_FEATURES)
                append_mask_rows.append(False)
                continue

            batter_this_ball = strikers[i]
            non_striker_this_ball = non_strikers[i]
            bowler_name = step_bowlers[i]
            u_ext = u_extras[i]
            cls_id = cls_ids[i]
            is_impact_ball = 0.0

            if u_ext < WIDE_PROB:
                extra_id = EXTRA_TYPE_TO_ID["wides"]
                bat_runs = 0
                ext_runs = 1
                tot_runs = 1
                is_wicket = 0.0
                is_legal = False
                extras_counts[i] += 1
            elif u_ext < WIDE_PROB + NOBALL_PROB:
                extra_id = EXTRA_TYPE_TO_ID["noballs"]
                bat_runs = OUTCOME_RUNS_MAP[cls_id]
                ext_runs = 1
                tot_runs = bat_runs + 1
                is_wicket = 0.0
                is_legal = False
                extras_counts[i] += 1
            else:
                extra_id = EXTRA_TYPE_TO_ID["none"]
                is_wicket = 1.0 if cls_id == 6 else 0.0
                bat_runs = OUTCOME_RUNS_MAP[cls_id]
                ext_runs = 0
                tot_runs = bat_runs
                is_legal = True

            scores[i] += tot_runs
            wkts[i] += int(is_wicket)
            if is_legal:
                legal_balls[i] += 1
                bowler_balls_list[i][bowler_name] += 1
            recent_runs_list[i].append(tot_runs)
            recent_wkts_list[i].append(int(is_wicket))

            if is_wicket:
                if wkts[i] >= 5 and impact_avail[i] is not None:
                    strikers[i] = impact_avail[i] or strikers[i]
                    impact_avail[i] = None
                    is_impact_ball = 1.0
                elif batter_queues[i]:
                    strikers[i] = batter_queues[i].pop(0)
            elif bat_runs % 2 == 1:
                strikers[i], non_strikers[i] = non_strikers[i], strikers[i]

            if is_legal and legal_balls[i] % 6 == 0:
                strikers[i], non_strikers[i] = non_strikers[i], strikers[i]

            t_runs = target_runs_list[i]
            balls_rem = max(target_balls - legal_balls[i], 0)
            runs_need = max(t_runs - scores[i], 0) if t_runs > 0 else 0

            append_long_rows["batter_ids"].append(vocab.encode_player(batter_this_ball))
            append_long_rows["non_striker_ids"].append(vocab.encode_player(non_striker_this_ball))
            append_long_rows["bowler_ids"].append(vocab.encode_player(bowler_name))
            append_long_rows["batting_team_ids"].append(bat_team_id)
            append_long_rows["bowling_team_ids"].append(bowl_team_id)
            append_long_rows["venue_ids"].append(venue_id)
            append_long_rows["innings_ids"].append(innings_idx)
            append_long_rows["extra_type_ids"].append(extra_id)
            append_long_rows["wicket_kind_ids"].append(
                WICKET_KIND_TO_ID["caught"] if is_wicket else WICKET_KIND_TO_ID["none"]
            )

            append_cont_rows.append(
                [
                    step_overs[i] / 20.0,
                    step_ball_in_ov[i] / 6.0,
                    bat_runs / 6.0,
                    ext_runs / 6.0,
                    tot_runs / 6.0,
                    is_wicket,
                    is_impact_ball,
                    scores[i] / 250.0,
                    wkts[i] / 10.0,
                    balls_rem / 120.0,
                    t_runs / 250.0,
                    runs_need / 250.0,
                    step_pp[i],
                    toss_bat_first,
                    post_impact_flag,
                    sum(list(recent_runs_list[i])[-6:]) / 36.0,
                    sum(list(recent_wkts_list[i])[-6:]) / 3.0,
                    sum(recent_runs_list[i]) / 72.0,
                    sum(recent_wkts_list[i]) / 4.0,
                    venue_par_norm,
                ]
                + step_pairs[i]
            )
            append_chase_rows.append(
                compute_chase_state_vector(
                    scores[i], wkts[i], legal_balls[i], float(t_runs), target_balls
                )
            )
            append_mask_rows.append(True)

            if (t_runs > 0 and scores[i] >= t_runs) or wkts[i] >= 10 or legal_balls[i] >= target_balls:
                active[i] = False

        for k in SEQ_LONG_KEYS:
            t_col = torch.tensor(append_long_rows[k], dtype=torch.long, device=device).unsqueeze(1)
            cur_seq[k] = torch.cat([cur_seq[k], t_col], dim=1)
        cur_seq["cont_features"] = torch.cat(
            [
                cur_seq["cont_features"],
                torch.tensor(append_cont_rows, dtype=torch.float32, device=device).unsqueeze(1),
            ],
            dim=1,
        )
        cur_seq["chase_state"] = torch.cat(
            [
                cur_seq["chase_state"],
                torch.tensor(append_chase_rows, dtype=torch.float32, device=device).unsqueeze(1),
            ],
            dim=1,
        )
        cur_seq["attention_mask"] = torch.cat(
            [
                cur_seq["attention_mask"],
                torch.tensor(append_mask_rows, dtype=torch.bool, device=device).unsqueeze(1),
            ],
            dim=1,
        )

    return scores, extras_counts, cur_seq


def run_simulation(
    model: InningsEncoderDecoder,
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None,
    match: dict[str, Any],
    from_innings: int,
    from_over: int,
    num_sims: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run batched Monte Carlo simulation from Innings 1 (including Ball 1) or Innings 2."""
    t0 = time.perf_counter()
    rng = torch.Generator(device=device).manual_seed(seed)
    info = match["info"]
    match_id = match.get("match_id", "")
    match_date = info.get("date", "")
    venue_name = info.get("venue", "unknown")
    venue_id = vocab.encode_venue(venue_name)
    inns = [i for i in match["innings"] if not i.get("super_over", False)]
    team1 = inns[0]["team"]
    team2 = inns[1]["team"]
    team1_id = vocab.encode_team(team1)
    team2_id = vocab.encode_team(team2)

    post_impact = is_post_impact_rule(info)
    post_impact_flag = 1.0 if post_impact else 0.0
    venue_par_norm = (
        form_index.get_venue_par_norm(venue_name, post_impact, match_date, match_id)
        if form_index is not None
        else (PRIOR_INN1_POST_IMPACT if post_impact else PRIOR_INN1_PRE_IMPACT) / 250.0
    )

    toss = info.get("toss", {})
    toss_bat_1 = 1.0 if (
        (team1 == toss.get("winner") and toss.get("decision") == "bat")
        or (team1 != toss.get("winner") and toss.get("decision") == "field")
    ) else 0.0
    toss_bat_2 = 1.0 - toss_bat_1

    enc_b, dec_b, _, _, sb1, sb2, actual_inn1 = _build_single_match_tensors(
        match, vocab, form_index, device
    )

    xi1 = list(info.get("players", {}).get(team1, []))
    xi2 = list(info.get("players", {}).get(team2, []))
    pp1 = inns[0].get("powerplays", [{"from": 0.1, "to": 5.6, "type": "mandatory"}])
    pp2 = inns[1].get("powerplays", [{"from": 0.1, "to": 5.6, "type": "mandatory"}])

    target_info = inns[1].get("target", {})
    actual_target_runs = int(target_info.get("runs", actual_inn1 + 1))
    target_overs = float(target_info.get("overs", 20))
    target_balls = overs_to_balls(target_overs)
    max_balls_per_bowler = max(6, math.ceil(target_overs / 5.0) * 6)

    with torch.no_grad():
        if from_innings == 1:
            state1 = _prepare_innings_prefix(
                inns[0], enc_b, sb1, xi1, xi2, from_over,
                form_index, match_date, match_id, post_impact, device
            )
            state2_empty = _prepare_innings_prefix(
                inns[1], dec_b, sb2, xi2, xi1, 0,
                form_index, match_date, match_id, post_impact, device
            )
            inn1_scores, ext1_list, sim_enc = _rollout_innings_batched(
                model, vocab, form_index, state1, num_sims, 0, team1_id, team2_id,
                venue_id, venue_par_norm, toss_bat_1, post_impact_flag,
                pp1, [0] * num_sims, 120, 24, match_date, match_id, rng, device
            )
            sim_targets = [s + 1 for s in inn1_scores]
            enc_out = model.encoder(sim_enc)
            inn2_scores, ext2_list, _ = _rollout_innings_batched(
                model, vocab, form_index, state2_empty, num_sims, 1, team2_id, team1_id,
                venue_id, venue_par_norm, toss_bat_2, post_impact_flag,
                pp2, sim_targets, target_balls, max_balls_per_bowler,
                match_date, match_id, rng, device,
                memory=enc_out["sequence_output"],
                enc_mask=sim_enc["attention_mask"],
            )
            wins_team2 = sum(1 for s2, tgt in zip(inn2_scores, sim_targets) if s2 >= tgt)
            extras_total = sum(ext1_list) + sum(ext2_list)
            desc = (
                f"Full-match batched simulation from Innings 1 over {from_over} "
                f"({state1['score']}/{state1['wkts']} in {state1['legal_balls']} balls)"
            )
        else:
            state2 = _prepare_innings_prefix(
                inns[1], dec_b, sb2, xi2, xi1, from_over,
                form_index, match_date, match_id, post_impact, device
            )
            enc_out = model.encoder(enc_b)
            memory = enc_out["sequence_output"].expand(num_sims, -1, -1)
            enc_mask = enc_b["attention_mask"].expand(num_sims, -1)
            inn1_scores = [actual_inn1] * num_sims
            inn2_scores, ext2_list, _ = _rollout_innings_batched(
                model, vocab, form_index, state2, num_sims, 1, team2_id, team1_id,
                venue_id, venue_par_norm, toss_bat_2, post_impact_flag,
                pp2, [actual_target_runs] * num_sims, target_balls, max_balls_per_bowler,
                match_date, match_id, rng, device,
                memory=memory,
                enc_mask=enc_mask,
            )
            wins_team2 = sum(1 for s2 in inn2_scores if s2 >= actual_target_runs)
            extras_total = sum(ext2_list)
            desc = (
                f"Chase batched simulation from Innings 2 over {from_over} "
                f"({state2['score']}/{state2['wkts']} in {state2['legal_balls']} balls, Target {actual_target_runs})"
            )

    elapsed = time.perf_counter() - t0
    actual_winner = info.get("outcome", {}).get(
        "winner", info.get("outcome", {}).get("result", "unknown")
    )
    print(f"Match {match['match_id']} ({match_date}) | {team1} vs {team2} @ {venue_name}")
    print(desc)
    print(
        f"Monte Carlo ({num_sims} batched rollouts in {elapsed:.2f}s): "
        f"{team2} win rate = {wins_team2 / num_sims * 100:.1f}% "
        f"({team1} = {(num_sims - wins_team2) / num_sims * 100:.1f}%) | "
        f"mean 1st inn = {sum(inn1_scores)/num_sims:.1f} (actual {actual_inn1}) | "
        f"mean 2nd inn = {sum(inn2_scores)/num_sims:.1f} | "
        f"avg extras/sim = {extras_total / num_sims:.1f} | actual winner = {actual_winner}"
    )
    return {
        "team1": team1,
        "team2": team2,
        "team2_win_prob": wins_team2 / num_sims,
        "inn1_scores": inn1_scores,
        "inn2_scores": inn2_scores,
        "elapsed_sec": elapsed,
    }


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
