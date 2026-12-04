"""Dataset, vocabulary, and 1st-innings / 2nd-innings sequence tokenization."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from player_stats import (
    NUM_PLAYER_FORM_FEATURES,
    PRIOR_INN1_POST_IMPACT,
    PRIOR_INN1_PRE_IMPACT,
    PlayerFormIndex,
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

EXTRA_TYPE_TO_ID: dict[str, int] = {
    "none": 0,
    "wides": 1,
    "noballs": 2,
    "legbyes": 3,
    "byes": 4,
}

WICKET_KIND_TO_ID: dict[str, int] = {
    "none": 0,
    "bowled": 1,
    "caught": 2,
    "lbw": 3,
    "stumped": 4,
    "retired hurt": 5,
    "caught and bowled": 6,
    "run out": 7,
    "hit wicket": 8,
    "retired out": 9,
    "obstructing the field": 10,
    "other": 11,
}

# 7-class next-ball outcome mapping:
# 0: dot (0), 1: single (1), 2: double (2), 3: 3 or 5 runs, 4: four (4), 5: six+ (>=6), 6: wicket
NEXT_BALL_OUTCOME_LABELS: tuple[str, ...] = ("0", "1", "2", "3/5", "4", "6+", "wicket")
NUM_OUTCOME_CLASSES = len(NEXT_BALL_OUTCOME_LABELS)

# 15 ball/match state + 4 momentum (last 6/12 balls) + 1 venue_par + 11 player/H2H form
NUM_CONTINUOUS_FEATURES = 20 + NUM_PLAYER_FORM_FEATURES
NUM_NEXT_CONTINUOUS_FEATURES = 3 + NUM_PLAYER_FORM_FEATURES  # over, ball, pp + 11 player/H2H form
NUM_CHASE_STATE_FEATURES = 8  # explicit scoreboard math for win_head
NUM_EXTRA_CLASSES = len(EXTRA_TYPE_TO_ID)
NUM_WICKET_KINDS = len(WICKET_KIND_TO_ID)

SEQ_LONG_KEYS: tuple[str, ...] = (
    "batter_ids",
    "non_striker_ids",
    "bowler_ids",
    "batting_team_ids",
    "bowling_team_ids",
    "venue_ids",
    "innings_ids",
    "extra_type_ids",
    "wicket_kind_ids",
)


def resolve_extra_type(extras: dict[str, Any] | None) -> str:
    """Resolve delivery extras dict into a single canonical extra class."""
    if not extras:
        return "none"
    for key in ("wides", "noballs", "legbyes", "byes"):
        if key in extras:
            return key
    return "none"


def resolve_wicket_kind(wickets: list[dict[str, Any]] | None) -> str:
    """Resolve delivery wickets list into a canonical wicket kind string."""
    if not wickets:
        return "none"
    kind = str(wickets[0].get("kind", "other")).lower()
    return kind if kind in WICKET_KIND_TO_ID else "other"


def resolve_7class_outcome(total_runs: int, has_wicket: bool) -> int:
    """Map a delivery into one of 7 classes: 0, 1, 2, 3/5, 4, 6+, wicket."""
    if has_wicket:
        return 6
    if total_runs <= 2:
        return max(total_runs, 0)
    if total_runs in (3, 5):
        return 3
    if total_runs == 4:
        return 4
    return 5


def is_in_powerplay(over_num: int, ball_in_over: int, powerplays: list[dict[str, Any]]) -> bool:
    """Return True if (over_num, ball_in_over) falls within any powerplay interval."""
    ball_code = over_num + ball_in_over / 10.0
    for pp in powerplays:
        start = float(pp.get("from", 0.0))
        end = float(pp.get("to", -1.0))
        if start <= ball_code <= end:
            return True
    return False


def is_post_impact_rule(info: dict[str, Any]) -> bool:
    """Return True for matches played under the Impact Player rule (2023 onward)."""
    if "post_impact_rule" in info:
        return bool(info["post_impact_rule"])
    year_str = str(info.get("date", ""))[:4]
    return year_str.isdigit() and int(year_str) >= 2023


def overs_to_balls(overs_val: float | int) -> int:
    """Convert cricket overs notation (e.g. 9.2 -> 56 balls, 20 -> 120 balls) to legal balls."""
    whole_overs = int(overs_val)
    partial_balls = round((float(overs_val) - whole_overs) * 10)
    return whole_overs * 6 + partial_balls


def compute_chase_state_vector(
    cum_score: int,
    cum_wickets: int,
    legal_balls: int,
    target_runs: float,
    target_total_balls: int,
) -> list[float]:
    """Compute normalized non-leaking scoreboard features after a delivery completes."""
    balls_remaining = max(target_total_balls - legal_balls, 0)
    wickets_in_hand = max(10 - cum_wickets, 0)
    current_rr = cum_score * 6.0 / max(legal_balls, 1)

    if target_runs <= 0:
        return [
            0.0,
            balls_remaining / 120.0,
            wickets_in_hand / 10.0,
            min(current_rr / 24.0, 1.5),
            0.0,
            0.0,
            0.0,
            0.0,
        ]

    runs_needed = max(target_runs - cum_score, 0.0)
    if runs_needed == 0.0:
        req_rr = 0.0
    elif balls_remaining == 0:
        req_rr = 36.0
    else:
        req_rr = min(runs_needed * 6.0 / balls_remaining, 36.0)

    rate_diff = max(min((current_rr - req_rr) / 12.0, 1.5), -1.5)
    target_reached = 1.0 if cum_score >= target_runs else 0.0
    chase_failed = 1.0 if (
        runs_needed >= 2.0 and (balls_remaining == 0 or cum_wickets >= 10)
    ) else 0.0

    return [
        runs_needed / 250.0,
        balls_remaining / 120.0,
        wickets_in_hand / 10.0,
        min(current_rr / 24.0, 1.5),
        min(req_rr / 24.0, 1.5),
        rate_diff,
        target_reached,
        chase_failed,
    ]


@dataclass
class MatchVocab:
    """Categorical vocabularies for players, teams, and venues."""

    player_to_id: dict[str, int]
    team_to_id: dict[str, int]
    venue_to_id: dict[str, int]

    @classmethod
    def build(cls, matches: list[dict[str, Any]]) -> "MatchVocab":
        """Build vocabularies strictly from the provided training matches."""
        players: set[str] = set()
        teams: set[str] = set()
        venues: set[str] = set()

        for match in matches:
            info = match["info"]
            venues.add(info.get("venue", "unknown"))
            teams.update(info.get("teams", []))
            for plist in info.get("players", {}).values():
                players.update(plist)
            for inn in match.get("innings", []):
                teams.add(inn["team"])
                for ov in inn.get("overs", []):
                    for d in ov.get("deliveries", []):
                        players.add(d["batter"])
                        players.add(d["bowler"])
                        players.add(d["non_striker"])

        return cls(
            player_to_id=cls._make_mapping(players),
            team_to_id=cls._make_mapping(teams),
            venue_to_id=cls._make_mapping(venues),
        )

    @staticmethod
    def _make_mapping(items: set[str]) -> dict[str, int]:
        mapping = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for idx, item in enumerate(sorted(items), start=2):
            mapping[item] = idx
        return mapping

    def encode_player(self, name: str) -> int:
        return self.player_to_id.get(name, self.player_to_id[UNK_TOKEN])

    def encode_team(self, name: str) -> int:
        return self.team_to_id.get(name, self.team_to_id[UNK_TOKEN])

    def encode_venue(self, name: str) -> int:
        return self.venue_to_id.get(name, self.venue_to_id[UNK_TOKEN])

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "player_to_id": self.player_to_id,
            "team_to_id": self.team_to_id,
            "venue_to_id": self.venue_to_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, int]]) -> "MatchVocab":
        return cls(
            player_to_id=dict(data["player_to_id"]),
            team_to_id=dict(data["team_to_id"]),
            venue_to_id=dict(data["venue_to_id"]),
        )


def _default_pair_form() -> list[float]:
    dv = PlayerFormIndex.default_player_vector()
    return dv[:4] + dv[4:8] + PlayerFormIndex.default_h2h_vector()


def _build_next_query(
    seq_tensors: dict[str, torch.Tensor], pre_ball_cont: list[list[float]]
) -> dict[str, torch.Tensor]:
    next_batter = torch.cat([seq_tensors["batter_ids"][1:], torch.zeros(1, dtype=torch.long)])
    next_non_striker = torch.cat(
        [seq_tensors["non_striker_ids"][1:], torch.zeros(1, dtype=torch.long)]
    )
    next_bowler = torch.cat([seq_tensors["bowler_ids"][1:], torch.zeros(1, dtype=torch.long)])
    next_cont = torch.tensor(
        pre_ball_cont[1:] + [[0.0] * NUM_NEXT_CONTINUOUS_FEATURES], dtype=torch.float32
    )
    return {
        "batter_ids": next_batter,
        "non_striker_ids": next_non_striker,
        "bowler_ids": next_bowler,
        "cont_features": next_cont,
    }


def encode_innings_sequence(
    inn: dict[str, Any],
    inn_idx: int,
    info: dict[str, Any],
    vocab: MatchVocab,
    match_id: str = "",
    form_index: PlayerFormIndex | None = None,
) -> tuple[dict[str, torch.Tensor], list[int], list[list[float]], int]:
    """Encode one innings into delivery tensors, 7-class outcomes, pre-ball queries, and final score."""
    teams = info.get("teams", [])
    match_date = info.get("date", "")
    venue_name = info.get("venue", "unknown")
    venue_id = vocab.encode_venue(venue_name)
    toss = info.get("toss", {})
    toss_winner = toss.get("winner", "")
    toss_decision = toss.get("decision", "")
    post_impact = is_post_impact_rule(info)
    post_impact_flag = 1.0 if post_impact else 0.0

    if form_index is not None:
        venue_par_norm = form_index.get_venue_par_norm(
            venue_name, post_impact, match_date, match_id
        )
    else:
        venue_par_norm = (
            PRIOR_INN1_POST_IMPACT if post_impact else PRIOR_INN1_PRE_IMPACT
        ) / 250.0

    batting_team = inn["team"]
    bowling_team = next((t for t in teams if t != batting_team), batting_team)
    bat_team_id = vocab.encode_team(batting_team)
    bowl_team_id = vocab.encode_team(bowling_team)
    capped_inn_idx = min(inn_idx, 3)

    toss_bat_first = 1.0 if (
        (batting_team == toss_winner and toss_decision == "bat")
        or (batting_team != toss_winner and toss_decision == "field")
    ) else 0.0

    powerplays = inn.get("powerplays", [])
    target_info = inn.get("target", {})
    target_runs = float(target_info.get("runs", 0))
    target_total_balls = overs_to_balls(target_info.get("overs", 20))

    batter_ids: list[int] = []
    non_striker_ids: list[int] = []
    bowler_ids: list[int] = []
    batting_team_ids: list[int] = []
    bowling_team_ids: list[int] = []
    venue_ids: list[int] = []
    innings_ids: list[int] = []
    extra_type_ids: list[int] = []
    wicket_kind_ids: list[int] = []
    cont_features: list[list[float]] = []
    chase_state: list[list[float]] = []
    pre_ball_cont: list[list[float]] = []
    outcomes_7: list[int] = []

    cum_score = 0
    cum_wickets = 0
    legal_balls = 0
    recent_runs_12: deque[int] = deque(maxlen=12)
    recent_wkts_12: deque[int] = deque(maxlen=12)

    default_pair = _default_pair_form()

    for over_obj in inn.get("overs", []):
        over_num = int(over_obj["over"])
        for ball_pos, deliv in enumerate(over_obj.get("deliveries", []), start=1):
            runs = deliv.get("runs", {})
            batter_runs = int(runs.get("batter", 0))
            extras_runs = int(runs.get("extras", 0))
            total_runs = int(runs.get("total", 0))

            extra_type = resolve_extra_type(deliv.get("extras"))
            extra_id = EXTRA_TYPE_TO_ID[extra_type]

            wickets = deliv.get("wickets")
            wicket_kind = resolve_wicket_kind(wickets)
            wicket_id = WICKET_KIND_TO_ID[wicket_kind]
            has_wicket = bool(wickets)
            is_wicket = 1.0 if has_wicket else 0.0

            if extra_type not in ("wides", "noballs"):
                legal_balls += 1

            cum_score += total_runs
            cum_wickets += int(is_wicket)
            recent_runs_12.append(total_runs)
            recent_wkts_12.append(int(is_wicket))

            last_6_runs = sum(list(recent_runs_12)[-6:]) / 36.0
            last_6_wkts = sum(list(recent_wkts_12)[-6:]) / 3.0
            last_12_runs = sum(recent_runs_12) / 72.0
            last_12_wkts = sum(recent_wkts_12) / 4.0

            replacements = deliv.get("replacements", {}).get("match", [])
            is_impact_sub = 1.0 if any(
                r.get("reason") == "impact_player" for r in replacements
            ) else 0.0

            pp_flag = 1.0 if is_in_powerplay(over_num, ball_pos, powerplays) else 0.0
            balls_remaining = max(target_total_balls - legal_balls, 0)
            runs_needed = max(target_runs - cum_score, 0.0) if target_runs > 0 else 0.0

            if form_index is not None:
                pair_form = form_index.get_pair_form(
                    deliv["batter"], deliv["bowler"], match_date, match_id
                )
            else:
                pair_form = default_pair

            batter_ids.append(vocab.encode_player(deliv["batter"]))
            non_striker_ids.append(vocab.encode_player(deliv["non_striker"]))
            bowler_ids.append(vocab.encode_player(deliv["bowler"]))
            batting_team_ids.append(bat_team_id)
            bowling_team_ids.append(bowl_team_id)
            venue_ids.append(venue_id)
            innings_ids.append(capped_inn_idx)
            extra_type_ids.append(extra_id)
            wicket_kind_ids.append(wicket_id)

            cont_features.append(
                [
                    over_num / 20.0,
                    min(ball_pos, 10) / 6.0,
                    batter_runs / 6.0,
                    extras_runs / 6.0,
                    total_runs / 6.0,
                    is_wicket,
                    is_impact_sub,
                    cum_score / 250.0,
                    cum_wickets / 10.0,
                    balls_remaining / 120.0,
                    target_runs / 250.0,
                    runs_needed / 250.0,
                    pp_flag,
                    toss_bat_first,
                    post_impact_flag,
                    last_6_runs,
                    last_6_wkts,
                    last_12_runs,
                    last_12_wkts,
                    venue_par_norm,
                ]
                + pair_form
            )
            chase_state.append(
                compute_chase_state_vector(
                    cum_score=cum_score,
                    cum_wickets=cum_wickets,
                    legal_balls=legal_balls,
                    target_runs=target_runs,
                    target_total_balls=target_total_balls,
                )
            )
            pre_ball_cont.append(
                [over_num / 20.0, min(ball_pos, 10) / 6.0, pp_flag] + pair_form
            )
            outcomes_7.append(resolve_7class_outcome(total_runs, has_wicket))

    tensors = {
        "batter_ids": torch.tensor(batter_ids, dtype=torch.long),
        "non_striker_ids": torch.tensor(non_striker_ids, dtype=torch.long),
        "bowler_ids": torch.tensor(bowler_ids, dtype=torch.long),
        "batting_team_ids": torch.tensor(batting_team_ids, dtype=torch.long),
        "bowling_team_ids": torch.tensor(bowling_team_ids, dtype=torch.long),
        "venue_ids": torch.tensor(venue_ids, dtype=torch.long),
        "innings_ids": torch.tensor(innings_ids, dtype=torch.long),
        "extra_type_ids": torch.tensor(extra_type_ids, dtype=torch.long),
        "wicket_kind_ids": torch.tensor(wicket_kind_ids, dtype=torch.long),
        "cont_features": torch.tensor(cont_features, dtype=torch.float32),
        "chase_state": torch.tensor(chase_state, dtype=torch.float32),
    }
    return tensors, outcomes_7, pre_ball_cont, cum_score


def resolve_team_win_label(match: dict[str, Any], team: str) -> float:
    """Return 1.0 if team won, 0.0 if lost, or -1.0 if no result."""
    outcome = match["info"].get("outcome", {})
    winner = outcome.get("winner") or outcome.get("eliminator")
    if not winner:
        return -1.0
    return 1.0 if winner == team else 0.0


def encode_innings_pair(
    match: dict[str, Any],
    vocab: MatchVocab,
    form_index: PlayerFormIndex | None = None,
) -> dict[str, Any] | None:
    """Pair 1st innings (encoder) and 2nd innings (decoder) with rolling player form and targets."""
    regular_innings = [
        inn for inn in match.get("innings", []) if not inn.get("super_over", False)
    ]
    if len(regular_innings) < 2:
        return None

    match_id = match.get("match_id", "")
    enc_seq, enc_outcomes, enc_pre_ball, inn1_final_total = encode_innings_sequence(
        regular_innings[0], 0, match["info"], vocab, match_id=match_id, form_index=form_index
    )
    dec_seq, dec_outcomes, dec_pre_ball, _ = encode_innings_sequence(
        regular_innings[1], 1, match["info"], vocab, match_id=match_id, form_index=form_index
    )

    t1 = enc_seq["batter_ids"].numel()
    t2 = dec_seq["batter_ids"].numel()
    if t1 <= 1 or t2 <= 1:
        return None

    enc_next_query = _build_next_query(enc_seq, enc_pre_ball)
    dec_next_query = _build_next_query(dec_seq, dec_pre_ball)

    target_enc_outcome = enc_outcomes[1:] + [-100]
    target_outcome = dec_outcomes[1:] + [-100]
    chase_win = resolve_team_win_label(match, regular_innings[1]["team"])
    inn1_win = resolve_team_win_label(match, regular_innings[0]["team"])

    return {
        "enc": enc_seq,
        "dec": dec_seq,
        "enc_next_query": enc_next_query,
        "next_query": dec_next_query,
        "target_outcome": torch.tensor(target_outcome, dtype=torch.long),
        "target_win": torch.tensor([chase_win] * t2, dtype=torch.float32),
        "target_enc_outcome": torch.tensor(target_enc_outcome, dtype=torch.long),
        "target_enc_win": torch.tensor([inn1_win] * t1, dtype=torch.float32),
        "target_enc_total": torch.tensor([inn1_final_total / 250.0] * t1, dtype=torch.float32),
        "post_impact_rule": is_post_impact_rule(match["info"]),
    }


class InningsChaseDataset(Dataset):
    """Dataset pairing 1st innings (encoder) with 2nd innings chase (decoder)."""

    def __init__(
        self,
        matches: list[dict[str, Any]],
        vocab: MatchVocab,
        form_index: PlayerFormIndex | None = None,
    ) -> None:
        self.vocab = vocab
        self.form_index = form_index
        self.samples: list[dict[str, Any]] = []
        for match in matches:
            pair = encode_innings_pair(match, vocab, form_index=form_index)
            if pair is not None:
                self.samples.append(pair)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def _pad_sequence_group(
    items: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Pad a list of innings feature dicts into batched tensors with attention_mask."""
    batch_size = len(items)
    max_len = max(it["batter_ids"].shape[0] for it in items)

    out: dict[str, torch.Tensor] = {
        k: torch.zeros((batch_size, max_len), dtype=torch.long) for k in SEQ_LONG_KEYS
    }
    out["cont_features"] = torch.zeros(
        (batch_size, max_len, NUM_CONTINUOUS_FEATURES), dtype=torch.float32
    )
    out["chase_state"] = torch.zeros(
        (batch_size, max_len, NUM_CHASE_STATE_FEATURES), dtype=torch.float32
    )
    out["attention_mask"] = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for b_idx, it in enumerate(items):
        seq_len = it["batter_ids"].shape[0]
        for k in SEQ_LONG_KEYS:
            out[k][b_idx, :seq_len] = it[k]
        out["cont_features"][b_idx, :seq_len] = it["cont_features"]
        out["chase_state"][b_idx, :seq_len] = it["chase_state"]
        out["attention_mask"][b_idx, :seq_len] = True

    return out


def _pad_next_query_group(
    items: list[dict[str, torch.Tensor]], max_len: int
) -> dict[str, torch.Tensor]:
    batch_size = len(items)
    out: dict[str, torch.Tensor] = {
        "batter_ids": torch.zeros((batch_size, max_len), dtype=torch.long),
        "non_striker_ids": torch.zeros((batch_size, max_len), dtype=torch.long),
        "bowler_ids": torch.zeros((batch_size, max_len), dtype=torch.long),
        "cont_features": torch.zeros(
            (batch_size, max_len, NUM_NEXT_CONTINUOUS_FEATURES), dtype=torch.float32
        ),
    }
    for b_idx, nq in enumerate(items):
        seq_len = nq["batter_ids"].shape[0]
        for k in ("batter_ids", "non_striker_ids", "bowler_ids", "cont_features"):
            out[k][b_idx, :seq_len] = nq[k]
    return out


def collate_innings_pair_batch(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collate variable-length 1st and 2nd innings pairs into a uniform batch."""
    enc_batch = _pad_sequence_group([item["enc"] for item in batch])
    dec_batch = _pad_sequence_group([item["dec"] for item in batch])

    batch_size = len(batch)
    max_t1 = enc_batch["batter_ids"].shape[1]
    max_t2 = dec_batch["batter_ids"].shape[1]

    enc_next_query = _pad_next_query_group([item["enc_next_query"] for item in batch], max_t1)
    dec_next_query = _pad_next_query_group([item["next_query"] for item in batch], max_t2)

    target_outcome = torch.full((batch_size, max_t2), -100, dtype=torch.long)
    target_win = torch.full((batch_size, max_t2), -1.0, dtype=torch.float32)
    target_enc_outcome = torch.full((batch_size, max_t1), -100, dtype=torch.long)
    target_enc_win = torch.full((batch_size, max_t1), -1.0, dtype=torch.float32)
    target_enc_total = torch.full((batch_size, max_t1), -1.0, dtype=torch.float32)

    for b_idx, item in enumerate(batch):
        t1 = item["target_enc_win"].shape[0]
        t2 = item["target_outcome"].shape[0]
        target_outcome[b_idx, :t2] = item["target_outcome"]
        target_win[b_idx, :t2] = item["target_win"]
        target_enc_outcome[b_idx, :t1] = item["target_enc_outcome"]
        target_enc_win[b_idx, :t1] = item["target_enc_win"]
        target_enc_total[b_idx, :t1] = item["target_enc_total"]

    return {
        "enc": enc_batch,
        "dec": dec_batch,
        "enc_next_query": enc_next_query,
        "next_query": dec_next_query,
        "target_outcome": target_outcome,
        "target_win": target_win,
        "target_enc_outcome": target_enc_outcome,
        "target_enc_win": target_enc_win,
        "target_enc_total": target_enc_total,
    }


def load_filtered_matches(path: Path) -> list[dict[str, Any]]:
    """Load filtered matches JSON produced by filter_matches.py."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def split_matches_chronologically(
    matches: list[dict[str, Any]],
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split already chronologically sorted matches into train/val/test without leakage."""
    n = len(matches)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return matches[:train_end], matches[train_end:val_end], matches[val_end:]


def split_matches_random(
    matches: list[dict[str, Any]],
    train_frac: float = 0.8,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Randomly split matches into reproducible (train, test) suites."""
    shuffled = list(matches)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    train_end = int(len(shuffled) * train_frac)
    return shuffled[:train_end], shuffled[train_end:]
