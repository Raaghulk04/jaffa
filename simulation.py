"""Batched Monte Carlo rollouts and cricket state updates."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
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
    is_in_powerplay,
    is_post_impact_rule,
    overs_to_balls,
)
from encoder import InningsEncoderDecoder
from changes import available_players, prepare_scenario
from match_tensors import build_innings_tensors
from player_stats import PlayerFormIndex

OUTCOME_RUNS_MAP = (0, 1, 2, 3, 4, 6, 0)
WIDE_PROB = 0.033
NOBALL_PROB = 0.004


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
        raise ValueError("No eligible bowler remains within the bowling quota")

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
    inn: dict[str, Any], seq_b: dict[str, torch.Tensor],
    sb: list[tuple[int, int, int, int]], batting_xi: list[str], defending_xi: list[str],
    from_over: int, form_index: PlayerFormIndex | None, match_date: str,
    match_id: str, post_impact: bool, device: torch.device,
    prefix_len: int | None = None, incoming_batter: str | None = None,
) -> dict[str, Any]:
    """Reconstruct the state after the last retained delivery, including strike changes."""
    if prefix_len is None:
        prefix_len = sum(1 for over, *_ in sb if over < from_over)
    prefix = [d for over in inn.get("overs", []) for d in over.get("deliveries", [])][:prefix_len]
    seen = {p for d in prefix for p in (d["batter"], d["non_striker"])}
    seen.update(w["player_out"] for d in prefix for w in d.get("wickets", []))
    remaining = [p for p in batting_xi if p not in seen]
    bowler_balls: dict[str, int] = defaultdict(int)
    for delivery in prefix:
        if not ({"wides", "noballs"} & delivery.get("extras", {}).keys()):
            bowler_balls[delivery["bowler"]] += 1

    score, wickets, legal_balls = sb[prefix_len - 1][1:] if prefix_len else (0, 0, 0)
    last_bowler = prefix[-1]["bowler"] if prefix else None
    if prefix:
        last = prefix[-1]
        striker, non_striker = last["batter"], last["non_striker"]
        for wicket in last.get("wickets", []):
            next_batter = incoming_batter or (remaining[0] if remaining else "Unknown")
            if next_batter in remaining:
                remaining.remove(next_batter)
            if wicket["player_out"] == striker:
                striker = next_batter
            elif wicket["player_out"] == non_striker:
                non_striker = next_batter
        extras = last.get("extras", {})
        rotation_runs = last["runs"]["total"] - int("wides" in extras) - int("noballs" in extras)
        if not last.get("wickets") and rotation_runs % 2:
            striker, non_striker = non_striker, striker
        legal = not ({"wides", "noballs"} & extras.keys())
        over_finished = legal and legal_balls % 6 == 0
        if over_finished:
            striker, non_striker = non_striker, striker
        current_bowler = None if over_finished else last_bowler
    else:
        striker = batting_xi[0] if batting_xi else "Unknown"
        non_striker = batting_xi[1] if len(batting_xi) > 1 else striker
        remaining = [p for p in batting_xi if p not in (striker, non_striker)]
        current_bowler = None

    impact_used = any(
        r.get("reason") == "impact_player" and r.get("team") == inn["team"]
        for d in prefix for r in d.get("replacements", {}).get("match", [])
    )
    impact_candidate = remaining.pop(-1) if post_impact and not impact_used and len(batting_xi) > 11 and remaining else None
    # Use only observed history and the supplied squad, never future recorded bowlers.
    bowlers = list(dict.fromkeys([d["bowler"] for d in prefix if d["bowler"] in defending_xi] + defending_xi))
    return {
        "cur_seq": {k: v[:, :prefix_len].clone() for k, v in seq_b.items()} if prefix_len else _empty_seq_batch(device),
        "prefix_len": prefix_len,
        "init_over": sb[prefix_len - 1][0] if prefix_len else 0,
        "score": score, "wkts": wickets, "legal_balls": legal_balls,
        "striker": striker, "non_striker": non_striker,
        "batter_queue": remaining, "bowler_balls": bowler_balls,
        "observed_bowlers": bowlers,
        "prev_bowler": last_bowler, "current_over_bowler": current_bowler,
        "impact_candidate": impact_candidate,
        "recent_runs": deque((d["runs"]["total"] for d in prefix[-12:]), maxlen=12),
        "recent_wkts": deque((int(bool(d.get("wickets"))) for d in prefix[-12:]), maxlen=12),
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
            if cur_over_bowlers[i] is None:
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
                cur_over_bowlers[i] = None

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


def _set_next_bowler(state, bowler, quota, total_balls, target):
    if bowler is None:
        return
    if state["wkts"] >= 10 or state["legal_balls"] >= total_balls or (target and state["score"] >= target):
        raise ValueError("This innings has ended; no next over can be bowled")
    if state["legal_balls"] % 6 or state["current_over_bowler"] is not None:
        raise ValueError("A bowling change requires a completed-over checkpoint")
    if bowler == state["prev_bowler"]:
        raise ValueError("A bowler cannot bowl consecutive overs")
    required = min(6, total_balls - state["legal_balls"])
    if state["bowler_balls"][bowler] + required > quota:
        raise ValueError("Bowler has insufficient bowling quota for the next over")
    state["current_over_bowler"] = bowler


@torch.inference_mode()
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
    change: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run batched Monte Carlo simulation from Innings 1 (including Ball 1) or Innings 2."""
    if from_innings not in (1, 2):
        raise ValueError("from_innings must be 1 or 2")
    if num_sims < 1:
        raise ValueError("num_sims must be positive")
    if from_over < 0:
        raise ValueError("from_over must be non-negative")
    t0 = time.perf_counter()
    rng = torch.Generator(device=device).manual_seed(seed)
    # Historical total is reported for comparison only, never used for a first-innings rollout.
    historical_first = next(i for i in match["innings"] if not i.get("super_over", False))
    actual_inn1 = sum(d["runs"]["total"] for o in historical_first["overs"] for d in o["deliveries"])
    match, prefix_len, incoming_batter, forced_bowler = prepare_scenario(
        match, from_innings, from_over, change,
    )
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

    enc_b, _, sb1, _ = build_innings_tensors(
        inns[0], 0, info, vocab, match_id, form_index, device,
    )
    dec_b, _, sb2, _ = build_innings_tensors(
        inns[1], 1, info, vocab, match_id, form_index, device,
    )

    xi1 = available_players(match, team1)
    xi2 = available_players(match, team2)
    pp1 = inns[0].get("powerplays", [{"from": 0.1, "to": 5.6, "type": "mandatory"}])
    pp2 = inns[1].get("powerplays", [{"from": 0.1, "to": 5.6, "type": "mandatory"}])

    target_info = inns[1].get("target", {})
    actual_target_runs = int(target_info.get("runs", actual_inn1 + 1))
    scheduled_overs = float(info.get("overs", 20))
    target_overs = float(target_info.get("overs", scheduled_overs))
    target_balls = overs_to_balls(target_overs)
    max_balls_per_bowler = max(6, math.ceil(target_overs / 5.0) * 6)
    checkpoint_label = f"delivery {prefix_len}" if change and change["type"].startswith("delivery_") else f"over {from_over}"

    if from_innings == 1:
        state1 = _prepare_innings_prefix(
            inns[0], enc_b, sb1, xi1, xi2, from_over,
            form_index, match_date, match_id, post_impact, device,
            prefix_len=prefix_len, incoming_batter=incoming_batter,
        )
        checkpoint = state1
        _set_next_bowler(state1, forced_bowler, max(6, math.ceil(scheduled_overs / 5) * 6),
                         overs_to_balls(scheduled_overs), 0)
        state2_empty = _prepare_innings_prefix(
            inns[1], dec_b, sb2, xi2, xi1, 0,
            form_index, match_date, match_id, post_impact, device
        )
        inn1_scores, ext1_list, sim_enc = _rollout_innings_batched(
            model, vocab, form_index, state1, num_sims, 0, team1_id, team2_id,
            venue_id, venue_par_norm, toss_bat_1, post_impact_flag,
            pp1, [0] * num_sims, overs_to_balls(scheduled_overs),
            max(6, math.ceil(scheduled_overs / 5) * 6), match_date, match_id, rng, device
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
            f"Full-match batched simulation from Innings 1 {checkpoint_label} "
            f"({state1['score']}/{state1['wkts']} in {state1['legal_balls']} balls)"
        )
    else:
        state2 = _prepare_innings_prefix(
            inns[1], dec_b, sb2, xi2, xi1, from_over,
            form_index, match_date, match_id, post_impact, device,
            prefix_len=prefix_len, incoming_batter=incoming_batter,
        )
        checkpoint = state2
        _set_next_bowler(state2, forced_bowler, max_balls_per_bowler,
                         target_balls, actual_target_runs)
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
            f"Chase batched simulation from Innings 2 {checkpoint_label} "
            f"({state2['score']}/{state2['wkts']} in {state2['legal_balls']} balls, Target {actual_target_runs})"
        )

    elapsed = time.perf_counter() - t0
    actual_winner = info.get("outcome", {}).get(
        "winner", info.get("outcome", {}).get("result", "unknown")
    )
    return {
        "match_id": str(match["match_id"]),
        "date": match_date,
        "venue": venue_name,
        "description": desc,
        "num_sims": num_sims,
        "actual_inn1": actual_inn1,
        "actual_winner": actual_winner,
        "avg_extras": extras_total / num_sims,
        "team1": team1,
        "team2": team2,
        "team2_win_prob": wins_team2 / num_sims,
        "inn1_scores": inn1_scores,
        "inn2_scores": inn2_scores,
        "elapsed_sec": elapsed,
        "change": change,
        "checkpoint": {
            "innings": from_innings, "delivery_index": prefix_len,
            "score": checkpoint["score"], "wickets": checkpoint["wkts"],
            "legal_balls": checkpoint["legal_balls"],
            "striker": checkpoint["striker"], "non_striker": checkpoint["non_striker"],
            "next_bowler": checkpoint["current_over_bowler"],
        },
    }
