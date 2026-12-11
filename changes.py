"""Validate one historical edit and keep only the history available at its checkpoint."""

from copy import deepcopy


def deliveries(innings):
    return [d for over in innings.get("overs", []) for d in over.get("deliveries", [])]


def truncate_innings(innings, count):
    """Keep the first count recorded deliveries, including illegal balls."""
    overs = []
    for over in innings.get("overs", []):
        if count <= 0:
            break
        kept = over["deliveries"][:count]
        overs.append({**over, "deliveries": kept})
        count -= len(kept)
    innings["overs"] = overs


def available_players(match, team):
    """Use the recorded squad, excluding players replaced out in the retained history."""
    players = list(match["info"].get("players", {}).get(team, []))
    for innings in match["innings"]:
        for delivery in deliveries(innings):
            for replacement in delivery.get("replacements", {}).get("match", []):
                if replacement.get("team") == team and replacement.get("out") in players:
                    players.remove(replacement["out"])
    return players


def prepare_scenario(match, from_innings, from_over, change=None):
    """Return a private match prefix, its delivery count, and optional player overrides."""
    if from_innings not in (1, 2):
        raise ValueError("from_innings must be 1 or 2")
    if from_over < 0 or from_over > 20:
        raise ValueError("from_over must be between 0 and 20")
    scenario = deepcopy(match)
    scenario["innings"] = [i for i in scenario["innings"] if not i.get("super_over", False)]
    if len(scenario["innings"]) < 2:
        raise ValueError("A simulation needs two regular innings")
    innings = scenario["innings"][from_innings - 1]
    recorded = deliveries(innings)
    kind = change.get("type") if change else None
    if kind not in (None, "delivery_runs", "delivery_wicket", "next_over_bowler"):
        raise ValueError("Unsupported simulation change")

    if kind in ("delivery_runs", "delivery_wicket"):
        count = change["delivery_index"]
        if not 1 <= count <= len(recorded):
            raise ValueError("delivery_index does not exist in this innings")
    else:
        count = sum(len(o["deliveries"]) for o in innings.get("overs", []) if o["over"] < from_over)
        legal = sum(not ({"wides", "noballs"} & d.get("extras", {}).keys()) for d in recorded[:count])
        if legal != from_over * 6:
            raise ValueError("Checkpoint exceeds completed overs in this innings")
    truncate_innings(innings, count)
    if from_innings == 1:
        # The chase has not happened. Keep its team, not its historical deliveries or target.
        scenario["innings"][1] = {"team": scenario["innings"][1]["team"], "overs": []}

    incoming = None
    if kind in ("delivery_runs", "delivery_wicket"):
        delivery = deliveries(innings)[-1]
        if {"wides", "noballs"} & delivery.get("extras", {}).keys():
            raise ValueError("Delivery edits currently require a legal ball")
        previous = recorded[:count - 1]
        if kind == "delivery_wicket":
            incoming = change["incoming_batter"]
            used = {p for d in previous + [delivery] for p in (d["batter"], d["non_striker"])}
            used.update(w["player_out"] for d in previous for w in d.get("wickets", []))
            if incoming not in available_players(scenario, innings["team"]):
                raise ValueError("Incoming batter must belong to the batting side and not be replaced out")
            if incoming in used:
                raise ValueError("Incoming batter must not already be batting, dismissed, or have batted")
            if sum(bool(d.get("wickets")) for d in previous) >= 9:
                raise ValueError("No incoming batter can enter after the tenth wicket")
            runs = 0
            delivery["wickets"] = [{"kind": "bowled", "player_out": delivery["batter"]}]
        else:
            runs = change["runs"]
            if runs not in (0, 1, 2, 3, 4, 6):
                raise ValueError("Replacement runs must be 0, 1, 2, 3, 4, or 6")
            delivery.pop("wickets", None)
        delivery["runs"] = {"batter": runs, "extras": 0, "total": runs}
        delivery.pop("extras", None)

    forced_bowler = change["bowler"] if kind == "next_over_bowler" else None
    if forced_bowler:
        bowling_team = next(i["team"] for i in scenario["innings"] if i["team"] != innings["team"])
        if forced_bowler not in available_players(scenario, bowling_team):
            raise ValueError("Bowler must belong to the fielding side and not be replaced out")
    return scenario, count, incoming, forced_bowler
