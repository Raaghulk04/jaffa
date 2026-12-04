"""Filter Cricsheet recent match JSONs to remove irrelevant administrative metadata."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

IRRELEVANT_INFO_KEYS = frozenset(
    {
        "officials",       # match_referees, umpires, tv_umpires, reserve_umpires
        "registry",        # internal Cricsheet hex IDs
        "player_of_match", # post-match award
        "city",            # redundant with venue
        "gender",          # constant (male)
        "match_type",      # constant (T20)
        "team_type",       # constant (club)
        "balls_per_over",  # constant (6)
        "overs",           # constant (20)
        "event",           # constant tournament name + match_number
    }
)


def filter_delivery(delivery: dict[str, Any]) -> dict[str, Any]:
    """Keep only ball-by-ball gameplay fields from a delivery record."""
    filtered: dict[str, Any] = {
        "batter": delivery["batter"],
        "bowler": delivery["bowler"],
        "non_striker": delivery["non_striker"],
        "runs": {
            "batter": delivery.get("runs", {}).get("batter", 0),
            "extras": delivery.get("runs", {}).get("extras", 0),
            "total": delivery.get("runs", {}).get("total", 0),
        },
    }

    if "extras" in delivery:
        filtered["extras"] = dict(delivery["extras"])

    if "wickets" in delivery:
        filtered["wickets"] = [
            {
                "kind": w.get("kind", "unknown"),
                "player_out": w.get("player_out"),
            }
            for w in delivery["wickets"]
        ]

    if "replacements" in delivery:
        filtered["replacements"] = delivery["replacements"]

    return filtered


def filter_match(raw_match: dict[str, Any], match_id: str) -> dict[str, Any]:
    """Strip irrelevant metadata (meta, officials, registry, reviews, etc.) from a match."""
    info = raw_match.get("info", {})
    dates = info.get("dates", [])
    match_date = dates[0] if dates else "unknown"
    year_str = match_date[:4]
    post_impact_rule = year_str.isdigit() and int(year_str) >= 2023

    filtered_info: dict[str, Any] = {
        "date": match_date,
        "season": str(info.get("season", "")),
        "post_impact_rule": post_impact_rule,
        "venue": info.get("venue", "unknown"),
        "teams": list(info.get("teams", [])),
        "toss": dict(info.get("toss", {})),
        "players": {
            team: list(plist) for team, plist in info.get("players", {}).items()
        },
    }
    if "outcome" in info:
        filtered_info["outcome"] = dict(info["outcome"])

    filtered_innings: list[dict[str, Any]] = []
    for inn in raw_match.get("innings", []):
        filtered_overs = []
        for over_obj in inn.get("overs", []):
            filtered_deliveries = [
                filter_delivery(d) for d in over_obj.get("deliveries", [])
            ]
            filtered_overs.append(
                {
                    "over": over_obj["over"],
                    "deliveries": filtered_deliveries,
                }
            )

        inn_record: dict[str, Any] = {
            "team": inn["team"],
            "super_over": bool(inn.get("super_over", False)),
            "overs": filtered_overs,
        }
        if "powerplays" in inn:
            inn_record["powerplays"] = inn["powerplays"]
        if "target" in inn:
            inn_record["target"] = inn["target"]

        filtered_innings.append(inn_record)

    return {
        "match_id": match_id,
        "info": filtered_info,
        "innings": filtered_innings,
    }


def build_filtered_dataset(input_dir: Path, output_path: Path) -> list[dict[str, Any]]:
    """Load all match JSON files in input_dir, filter them, sort chronologically, and save."""
    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {input_dir}")

    matches: list[dict[str, Any]] = []
    for path in json_files:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        matches.append(filter_match(raw, match_id=path.stem))

    matches.sort(key=lambda m: (m["info"]["date"], m["match_id"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(matches, f, indent=2)

    return matches


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter recent match JSONs to exclude irrelevant metadata."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("matches"),
        help="Directory containing match JSON files (default: matches)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/filtered_matches.json"),
        help="Output path for filtered matches JSON (default: data/filtered_matches.json)",
    )
    args = parser.parse_args()

    matches = build_filtered_dataset(args.input_dir, args.output)
    total_deliveries = sum(
        len(ov["deliveries"])
        for m in matches
        for inn in m["innings"]
        for ov in inn["overs"]
    )
    print(
        f"Filtered {len(matches)} matches ({total_deliveries} deliveries) -> {args.output}"
    )


if __name__ == "__main__":
    main()
