"""Leak-free rolling player form, batter-bowler H2H matchups, and venue-era par scores."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

NUM_BATTER_FORM_FEATURES = 4  # log_innings, avg, strike_rate, boundary_rate
NUM_BOWLER_FORM_FEATURES = 4  # log_innings, economy, wickets_per_4ov, dot_rate
NUM_H2H_FEATURES = 3          # log_balls, h2h_sr, h2h_dismissal_rate
NUM_PLAYER_FORM_FEATURES = NUM_BATTER_FORM_FEATURES + NUM_BOWLER_FORM_FEATURES + NUM_H2H_FEATURES

# League-average T20 priors used for Bayesian shrinkage on debutants / <UNK> players
PRIOR_BAT_AVG = 25.0
PRIOR_BAT_SR = 130.0
PRIOR_BAT_BOUNDARY = 0.17
PRIOR_BOWL_ECON = 8.0
PRIOR_BOWL_WKT_4OV = 1.1
PRIOR_BOWL_DOT = 0.36
PRIOR_H2H_DISMISSAL = 0.05
PRIOR_INN1_PRE_IMPACT = 160.0
PRIOR_INN1_POST_IMPACT = 183.0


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


@dataclass
class _H2HDelta:
    runs: int = 0
    balls: int = 0
    outs: int = 0


class PlayerFormIndex:
    """Tracks historical player form, batter-bowler H2H, and venue-era par strictly from train_matches."""

    def __init__(
        self,
        history_by_player: dict[str, list[tuple[tuple[str, str], list[float]]]],
        h2h_history: dict[str, list[tuple[tuple[str, str], list[float]]]] | None = None,
        venue_par_history: dict[str, list[tuple[tuple[str, str], float]]] | None = None,
        era_par_history: dict[str, list[tuple[tuple[str, str], float]]] | None = None,
    ) -> None:
        self._history = history_by_player
        self._keys = {
            p: [entry[0] for entry in entries] for p, entries in history_by_player.items()
        }
        self._h2h_history = h2h_history or {}
        self._h2h_keys = {
            k: [entry[0] for entry in entries] for k, entries in self._h2h_history.items()
        }
        self._venue_par_history = venue_par_history or {}
        self._venue_par_keys = {
            k: [entry[0] for entry in entries] for k, entries in self._venue_par_history.items()
        }
        self._era_par_history = era_par_history or {}
        self._era_par_keys = {
            k: [entry[0] for entry in entries] for k, entries in self._era_par_history.items()
        }

    @staticmethod
    def _h2h_key(batter: str, bowler: str) -> str:
        return f"{batter}||{bowler}"

    @staticmethod
    def _venue_era_key(venue: str, post_impact: bool) -> str:
        return f"{venue}||{'1' if post_impact else '0'}"

    @classmethod
    def build(cls, train_matches: list[dict[str, Any]]) -> "PlayerFormIndex":
        """Build cumulative historical snapshots strictly from train_matches."""
        sorted_train = sorted(
            train_matches, key=lambda m: (m["info"]["date"], m["match_id"])
        )

        deltas_by_player: dict[str, list[_PlayerMatchDelta]] = defaultdict(list)
        h2h_deltas: dict[str, list[tuple[tuple[str, str], _H2HDelta]]] = defaultdict(list)
        venue_totals: dict[str, list[tuple[tuple[str, str], int]]] = defaultdict(list)
        era_totals: dict[str, list[tuple[tuple[str, str], int]]] = defaultdict(list)

        for match in sorted_train:
            info = match["info"]
            sort_key = (info["date"], match["match_id"])
            year_str = str(info.get("date", ""))[:4]
            post_impact = bool(
                info.get("post_impact_rule", year_str.isdigit() and int(year_str) >= 2023)
            )
            era_key = "1" if post_impact else "0"
            venue_key = cls._venue_era_key(info.get("venue", "unknown"), post_impact)

            per_match: dict[str, _PlayerMatchDelta] = {}
            per_match_h2h: dict[str, _H2HDelta] = {}

            def get_delta(name: str) -> _PlayerMatchDelta:
                if name not in per_match:
                    per_match[name] = _PlayerMatchDelta(sort_key=sort_key)
                return per_match[name]

            batted_in_match: set[str] = set()
            bowled_in_match: set[str] = set()

            reg_inns = [
                inn for inn in match.get("innings", []) if not inn.get("super_over", False)
            ]
            if reg_inns:
                inn1_score = sum(
                    int(d.get("runs", {}).get("total", 0))
                    for ov in reg_inns[0].get("overs", [])
                    for d in ov.get("deliveries", [])
                )
                venue_totals[venue_key].append((sort_key, inn1_score))
                era_totals[era_key].append((sort_key, inn1_score))

            for inn in reg_inns:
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
                        bowler_conceded = tot_r - int(ext.get("byes", 0)) - int(ext.get("legbyes", 0))
                        bw.bowl_runs += max(bowler_conceded, 0)
                        if is_legal:
                            bw.bowl_balls += 1
                            if tot_r == 0:
                                bw.bowl_dots += 1

                        hk = cls._h2h_key(batter, bowler)
                        if hk not in per_match_h2h:
                            per_match_h2h[hk] = _H2HDelta()
                        hd = per_match_h2h[hk]
                        hd.runs += bat_r
                        if not is_wide:
                            hd.balls += 1

                        for w in d.get("wickets", []):
                            p_out = w.get("player_out")
                            if p_out:
                                get_delta(p_out).bat_outs += 1
                            if w.get("kind") not in (
                                "run out",
                                "retired hurt",
                                "retired out",
                                "obstructing the field",
                            ):
                                bw.bowl_wickets += 1
                                if p_out == batter:
                                    hd.outs += 1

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
            for hk, hd in per_match_h2h.items():
                h2h_deltas[hk].append((sort_key, hd))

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

        h2h_history: dict[str, list[tuple[tuple[str, str], list[float]]]] = {}
        for hk, items in h2h_deltas.items():
            r_sum = 0
            b_sum = 0
            o_sum = 0
            h_entries: list[tuple[tuple[str, str], list[float]]] = []
            for sk, hd in items:
                r_sum += hd.runs
                b_sum += hd.balls
                o_sum += hd.outs
                sr = ((r_sum + 0.18 * PRIOR_BAT_SR) * 100.0) / (b_sum + 18.0)
                dis = (o_sum + 18.0 * PRIOR_H2H_DISMISSAL) / (b_sum + 18.0)
                h_entries.append(
                    (
                        sk,
                        [
                            math.log1p(b_sum) / 5.0,
                            min(sr / 200.0, 1.5),
                            min(dis / 0.2, 1.5),
                        ],
                    )
                )
            h2h_history[hk] = h_entries

        era_par_history: dict[str, list[tuple[tuple[str, str], float]]] = {}
        for ek, items in era_totals.items():
            prior = PRIOR_INN1_POST_IMPACT if ek == "1" else PRIOR_INN1_PRE_IMPACT
            total_s = 0.0
            cnt = 0
            e_entries: list[tuple[tuple[str, str], float]] = []
            for sk, sc in items:
                total_s += sc
                cnt += 1
                par = (total_s + 5.0 * prior) / (cnt + 5.0)
                e_entries.append((sk, par / 250.0))
            era_par_history[ek] = e_entries

        venue_par_history: dict[str, list[tuple[tuple[str, str], float]]] = {}
        for vk, items in venue_totals.items():
            ek = vk.rsplit("||", 1)[-1]
            prior = PRIOR_INN1_POST_IMPACT if ek == "1" else PRIOR_INN1_PRE_IMPACT
            total_s = 0.0
            cnt = 0
            v_entries: list[tuple[tuple[str, str], float]] = []
            for sk, sc in items:
                total_s += sc
                cnt += 1
                par = (total_s + 5.0 * prior) / (cnt + 5.0)
                v_entries.append((sk, par / 250.0))
            venue_par_history[vk] = v_entries

        return cls(
            history,
            h2h_history=h2h_history,
            venue_par_history=venue_par_history,
            era_par_history=era_par_history,
        )

    @staticmethod
    def _summarize_cum(c: _PlayerMatchDelta) -> list[float]:
        bat_avg = (c.bat_runs + 5.0 * PRIOR_BAT_AVG) / (c.bat_outs + 5.0)
        bat_sr = ((c.bat_runs + 0.3 * PRIOR_BAT_SR) * 100.0) / (c.bat_balls + 30.0)
        bat_bnd = (c.bat_boundaries + 30.0 * PRIOR_BAT_BOUNDARY) / (c.bat_balls + 30.0)

        bowl_econ = ((c.bowl_runs + 5.0 * PRIOR_BOWL_ECON) * 6.0) / (c.bowl_balls + 30.0)
        bowl_wkt_4ov = ((c.bowl_wickets + 1.25 * PRIOR_BOWL_WKT_4OV) * 24.0) / (c.bowl_balls + 30.0)
        bowl_dot = (c.bowl_dots + 30.0 * PRIOR_BOWL_DOT) / (c.bowl_balls + 30.0)

        total_ov = max(c.pp_overs + c.mid_overs + c.death_overs, 1)
        return [
            math.log1p(c.bat_innings) / 5.0,
            min(bat_avg / 60.0, 1.5),
            min(bat_sr / 200.0, 1.5),
            min(bat_bnd / 0.4, 1.5),
            math.log1p(c.bowl_innings) / 5.0,
            min(bowl_econ / 12.0, 1.5),
            min(bowl_wkt_4ov / 3.0, 1.5),
            min(bowl_dot / 0.6, 1.5),
            c.pp_overs / total_ov,
            c.mid_overs / total_ov,
            c.death_overs / total_ov,
        ]

    @staticmethod
    def default_player_vector() -> list[float]:
        return [
            0.0,
            PRIOR_BAT_AVG / 60.0,
            PRIOR_BAT_SR / 200.0,
            PRIOR_BAT_BOUNDARY / 0.4,
            0.0,
            PRIOR_BOWL_ECON / 12.0,
            PRIOR_BOWL_WKT_4OV / 3.0,
            PRIOR_BOWL_DOT / 0.6,
            0.34,
            0.33,
            0.33,
        ]

    @staticmethod
    def default_h2h_vector() -> list[float]:
        return [
            0.0,
            PRIOR_BAT_SR / 200.0,
            PRIOR_H2H_DISMISSAL / 0.2,
        ]

    def get_player_summary(
        self, player: str, match_date: str, match_id: str
    ) -> list[float]:
        keys = self._keys.get(player)
        if not keys:
            return self.default_player_vector()
        idx = bisect_left(keys, (match_date, match_id)) - 1
        if idx < 0:
            return self.default_player_vector()
        return self._history[player][idx][1]

    def get_h2h_summary(
        self, batter: str, bowler: str, match_date: str, match_id: str
    ) -> list[float]:
        hk = self._h2h_key(batter, bowler)
        keys = self._h2h_keys.get(hk)
        if not keys:
            return self.default_h2h_vector()
        idx = bisect_left(keys, (match_date, match_id)) - 1
        if idx < 0:
            return self.default_h2h_vector()
        return self._h2h_history[hk][idx][1]

    def get_pair_form(
        self, batter: str, bowler: str, match_date: str, match_id: str
    ) -> list[float]:
        """Return 11-dim [batter_form(4), bowler_form(4), h2h(3)] strictly prior to the match."""
        b_vec = self.get_player_summary(batter, match_date, match_id)[:4]
        w_vec = self.get_player_summary(bowler, match_date, match_id)[4:8]
        h2h_vec = self.get_h2h_summary(batter, bowler, match_date, match_id)
        return b_vec + w_vec + h2h_vec

    def get_venue_par_norm(
        self, venue: str, post_impact: bool, match_date: str, match_id: str
    ) -> float:
        """Return prior venue+era par 1st-innings score divided by 250.0."""
        vk = self._venue_era_key(venue, post_impact)
        v_keys = self._venue_par_keys.get(vk)
        if v_keys:
            idx = bisect_left(v_keys, (match_date, match_id)) - 1
            if idx >= 0:
                return self._venue_par_history[vk][idx][1]

        ek = "1" if post_impact else "0"
        e_keys = self._era_par_keys.get(ek)
        if e_keys:
            idx = bisect_left(e_keys, (match_date, match_id)) - 1
            if idx >= 0:
                return self._era_par_history[ek][idx][1]

        return (PRIOR_INN1_POST_IMPACT if post_impact else PRIOR_INN1_PRE_IMPACT) / 250.0

    def get_bowler_phase_profile(
        self, bowler: str, match_date: str, match_id: str
    ) -> tuple[float, float, float]:
        s = self.get_player_summary(bowler, match_date, match_id)
        return (s[8], s[9], s[10])

    def to_dict(self) -> dict[str, Any]:
        return {
            "history": {
                p: [[list(k), vec] for k, vec in entries]
                for p, entries in self._history.items()
            },
            "h2h": {
                hk: [[list(k), vec] for k, vec in entries]
                for hk, entries in self._h2h_history.items()
            },
            "venue_par": {
                vk: [[list(k), val] for k, val in entries]
                for vk, entries in self._venue_par_history.items()
            },
            "era_par": {
                ek: [[list(k), val] for k, val in entries]
                for ek, entries in self._era_par_history.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlayerFormIndex":
        if "history" not in data:
            history = {
                p: [(tuple(k), [float(x) for x in vec]) for k, vec in entries]
                for p, entries in data.items()
            }
            return cls(history)

        history = {
            p: [(tuple(k), [float(x) for x in vec]) for k, vec in entries]
            for p, entries in data["history"].items()
        }
        h2h = {
            hk: [(tuple(k), [float(x) for x in vec]) for k, vec in entries]
            for hk, entries in data.get("h2h", {}).items()
        }
        venue_par = {
            vk: [(tuple(k), float(val)) for k, val in entries]
            for vk, entries in data.get("venue_par", {}).items()
        }
        era_par = {
            ek: [(tuple(k), float(val)) for k, val in entries]
            for ek, entries in data.get("era_par", {}).items()
        }
        return cls(
            history,
            h2h_history=h2h,
            venue_par_history=venue_par,
            era_par_history=era_par,
        )
