"""Leak-free rolling player batting/bowling form and phase usage statistics."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

NUM_BATTER_FORM_FEATURES = 4  # log_innings, avg, strike_rate, boundary_rate
NUM_BOWLER_FORM_FEATURES = 4  # log_innings, economy, wickets_per_4ov, dot_rate
NUM_PLAYER_FORM_FEATURES = NUM_BATTER_FORM_FEATURES + NUM_BOWLER_FORM_FEATURES

# League-average T20 priors used for Bayesian shrinkage on debutants / <UNK> players
PRIOR_BAT_AVG = 25.0
PRIOR_BAT_SR = 130.0
PRIOR_BAT_BOUNDARY = 0.17
PRIOR_BOWL_ECON = 8.0
PRIOR_BOWL_WKT_4OV = 1.1
PRIOR_BOWL_DOT = 0.36


@dataclass
class _PlayerMatchDelta:
    sort_key: tuple[str, str]
    bat_runs: int = 0
    bat_balls: int = 0
    bat_outs: int = 0
    bat_boundaries: int = 0
    bat_innings: int = 0
    bowl_runs: int = 0
    bowl_balls: int = 0
    bowl_wickets: int = 0
    bowl_dots: int = 0
    bowl_innings: int = 0
    pp_overs: int = 0
    mid_overs: int = 0
    death_overs: int = 0


class PlayerFormIndex:
    """Tracks per-player historical form strictly from training matches prior to each match."""

    def __init__(self, history_by_player: dict[str, list[tuple[tuple[str, str], list[float]]]]) -> None:
        self._history = history_by_player
        self._keys = {
            p: [entry[0] for entry in entries] for p, entries in history_by_player.items()
        }

    @classmethod
    def build(cls, train_matches: list[dict[str, Any]]) -> "PlayerFormIndex":
        """Build cumulative historical snapshots strictly from train_matches."""
        sorted_train = sorted(
            train_matches, key=lambda m: (m["info"]["date"], m["match_id"])
        )

        deltas_by_player: dict[str, list[_PlayerMatchDelta]] = defaultdict(list)

        for match in sorted_train:
            sort_key = (match["info"]["date"], match["match_id"])
            per_match: dict[str, _PlayerMatchDelta] = {}

            def get_delta(name: str) -> _PlayerMatchDelta:
                if name not in per_match:
                    per_match[name] = _PlayerMatchDelta(sort_key=sort_key)
                return per_match[name]

            batted_in_match: set[str] = set()
            bowled_in_match: set[str] = set()

            for inn in match.get("innings", []):
                if inn.get("super_over", False):
                    continue
                for ov in inn.get("overs", []):
                    over_num = int(ov["over"])
                    over_bowlers: set[str] = set()
                    for d in ov.get("deliveries", []):
                        batter = d["batter"]
                        bowler = d["bowler"]
                        batted_in_match.add(batter)
                        bowled_in_match.add(bowler)
                        over_bowlers.add(bowler)

                        runs = d.get("runs", {})
                        bat_r = int(runs.get("batter", 0))
                        tot_r = int(runs.get("total", 0))
                        ext = d.get("extras", {})
                        is_wide = "wides" in ext
                        is_noball = "noballs" in ext
                        is_legal = (not is_wide) and (not is_noball)

                        bd = get_delta(batter)
                        bd.bat_runs += bat_r
                        if not is_wide:
                            bd.bat_balls += 1
                        if bat_r in (4, 6):
                            bd.bat_boundaries += 1

                        bw = get_delta(bowler)
                        # Byes/legbyes are not charged to bowler runs conceded.
                        bowler_conceded = tot_r - int(ext.get("byes", 0)) - int(ext.get("legbyes", 0))
                        bw.bowl_runs += max(bowler_conceded, 0)
                        if is_legal:
                            bw.bowl_balls += 1
                            if tot_r == 0:
                                bw.bowl_dots += 1

                        for w in d.get("wickets", []):
                            p_out = w.get("player_out")
                            if p_out:
                                get_delta(p_out).bat_outs += 1
                            if w.get("kind") not in ("run out", "retired hurt", "retired out", "obstructing the field"):
                                bw.bowl_wickets += 1

                    for b_name in over_bowlers:
                        bw = get_delta(b_name)
                        if over_num < 6:
                            bw.pp_overs += 1
                        elif over_num < 15:
                            bw.mid_overs += 1
                        else:
                            bw.death_overs += 1

            for p in batted_in_match:
                per_match[p].bat_innings = 1
            for p in bowled_in_match:
                per_match[p].bowl_innings = 1

            for p, delta in per_match.items():
                deltas_by_player[p].append(delta)

        # Convert per-match deltas into cumulative pre-computed feature vectors.
        history: dict[str, list[tuple[tuple[str, str], list[float]]]] = {}
        for p, p_deltas in deltas_by_player.items():
            cum = _PlayerMatchDelta(sort_key=("", ""))
            entries: list[tuple[tuple[str, str], list[float]]] = []
            for d in p_deltas:
                cum.bat_runs += d.bat_runs
                cum.bat_balls += d.bat_balls
                cum.bat_outs += d.bat_outs
                cum.bat_boundaries += d.bat_boundaries
                cum.bat_innings += d.bat_innings
                cum.bowl_runs += d.bowl_runs
                cum.bowl_balls += d.bowl_balls
                cum.bowl_wickets += d.bowl_wickets
                cum.bowl_dots += d.bowl_dots
                cum.bowl_innings += d.bowl_innings
                cum.pp_overs += d.pp_overs
                cum.mid_overs += d.mid_overs
                cum.death_overs += d.death_overs
                entries.append((d.sort_key, cls._summarize_cum(cum)))
            history[p] = entries

        return cls(history)

    @staticmethod
    def _summarize_cum(c: _PlayerMatchDelta) -> list[float]:
        import math

        # Bayesian-shrunk batting stats
        bat_avg = (c.bat_runs + 5.0 * PRIOR_BAT_AVG) / (c.bat_outs + 5.0)
        bat_sr = ((c.bat_runs + 0.3 * PRIOR_BAT_SR) * 100.0) / (c.bat_balls + 30.0)
        bat_bnd = (c.bat_boundaries + 30.0 * PRIOR_BAT_BOUNDARY) / (c.bat_balls + 30.0)

        # Bayesian-shrunk bowling stats
        bowl_econ = ((c.bowl_runs + 5.0 * PRIOR_BOWL_ECON) * 6.0) / (c.bowl_balls + 30.0)
        bowl_wkt_4ov = ((c.bowl_wickets + 1.25 * PRIOR_BOWL_WKT_4OV) * 24.0) / (c.bowl_balls + 30.0)
        bowl_dot = (c.bowl_dots + 30.0 * PRIOR_BOWL_DOT) / (c.bowl_balls + 30.0)

        total_ov = max(c.pp_overs + c.mid_overs + c.death_overs, 1)
        return [
            # Batter features (0..3)
            math.log1p(c.bat_innings) / 5.0,
            min(bat_avg / 60.0, 1.5),
            min(bat_sr / 200.0, 1.5),
            min(bat_bnd / 0.4, 1.5),
            # Bowler features (4..7)
            math.log1p(c.bowl_innings) / 5.0,
            min(bowl_econ / 12.0, 1.5),
            min(bowl_wkt_4ov / 3.0, 1.5),
            min(bowl_dot / 0.6, 1.5),
            # Bowler phase weights (8..10) - used by simulator
            c.pp_overs / total_ov,
            c.mid_overs / total_ov,
            c.death_overs / total_ov,
        ]

    @staticmethod
    def default_player_vector() -> list[float]:
        import math

        return [
            math.log1p(0) / 5.0,
            PRIOR_BAT_AVG / 60.0,
            PRIOR_BAT_SR / 200.0,
            PRIOR_BAT_BOUNDARY / 0.4,
            math.log1p(0) / 5.0,
            PRIOR_BOWL_ECON / 12.0,
            PRIOR_BOWL_WKT_4OV / 3.0,
            PRIOR_BOWL_DOT / 0.6,
            0.34,
            0.33,
            0.33,
        ]

    def get_player_summary(
        self, player: str, match_date: str, match_id: str
    ) -> list[float]:
        """Return historical summary strictly prior to (match_date, match_id)."""
        keys = self._keys.get(player)
        if not keys:
            return self.default_player_vector()
        idx = bisect_left(keys, (match_date, match_id)) - 1
        if idx < 0:
            return self.default_player_vector()
        return self._history[player][idx][1]

    def get_pair_form(
        self, batter: str, bowler: str, match_date: str, match_id: str
    ) -> list[float]:
        """Return 8-dim [batter_form(4), bowler_form(4)] strictly prior to the match."""
        b_vec = self.get_player_summary(batter, match_date, match_id)[:4]
        w_vec = self.get_player_summary(bowler, match_date, match_id)[4:8]
        return b_vec + w_vec

    def get_bowler_phase_profile(
        self, bowler: str, match_date: str, match_id: str
    ) -> tuple[float, float, float]:
        """Return historical (powerplay, middle, death) over fractions for bowler."""
        s = self.get_player_summary(bowler, match_date, match_id)
        return (s[8], s[9], s[10])

    def to_dict(self) -> dict[str, list[list[Any]]]:
        return {
            p: [[list(k), vec] for k, vec in entries]
            for p, entries in self._history.items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, list[list[Any]]]) -> "PlayerFormIndex":
        history = {
            p: [(tuple(k), [float(x) for x in vec]) for k, vec in entries]
            for p, entries in data.items()
        }
        return cls(history)
