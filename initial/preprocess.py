import pandas as pd
import json
from collections import defaultdict
import csv

fieldnames = [
     "player_name", "match_id", "date", "opponent", "venue", "batting_team",
     "innings_number", "batting_position", "runs", "balls", "is_out"
]

def player_innings_producer():
    # 1. Open the target output file context cleanly 
    with open("player_innings_flat.csv", mode="w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        
        # Open and load your source data container
        with open("dataset.json", 'r') as file:
            data = json.load(file)
        
        for match in data:
            info: dict = match.get("info", {})
            match_date: str = info.get("dates", ["Unknown"])[0]
            venue: str = info.get("city", "Unknown")
            match_id: int = info.get("match_type_number")
            teams: list[str] = info.get("teams", [])

            # Skip checking if teams data wasn't captured or is structurally incomplete
            if len(teams) < 2:
                continue

            for inn_idx, innings in enumerate(match.get("innings", [])):
                batting_team: str = innings.get("team")
                bowling_team: str = [t for t in teams if t != batting_team][0]

                batters_order = []
                
                # Initialize numeric score trackers
                batter_runs = defaultdict(int)
                batter_balls = defaultdict(int)
                batter_out = defaultdict(int)

                for over in innings.get("overs", []):
                    for delivery in over.get("deliveries", []):
                        batter = delivery.get("batter")

                        if batter not in batters_order:
                             batters_order.append(batter)
                        
                        # Accumulate structural runs
                        runs = delivery.get("runs", {}).get("batter", 0)
                        batter_runs[batter] += runs 

                        # Tracking valid ball deliveries (excluding wides)
                        extras = delivery.get("extras", {})
                        if "wides" not in extras:
                            batter_balls[batter] += 1

                        # Process wicket dismissals safely
                        if "wickets" in delivery:
                             for detail in delivery.get("wickets", []):
                                  out_player = detail.get("player_out")
                                  if out_player:
                                       batter_out[out_player] = 1
                
                # Commit processed player statistics straight into the CSV file rows
                for pos, player in enumerate(batters_order):
                     if batter_balls[player] > 0 or batter_runs[player] > 0 or batter_out[player] == 1:
                        writer.writerow({
                             "player_name": player,
                             "match_id": match_id,
                             "date": match_date,
                             "opponent": bowling_team,
                             "venue": venue,
                             "batting_team": batting_team,
                             "innings_number": inn_idx + 1, # 1-indexed for standard analysis layouts
                             "batting_position": pos + 1,   # 1-indexed (Opener is 1, No.3 is 2, etc.)
                             "runs": batter_runs[player],
                             "balls": batter_balls[player],
                             "is_out": batter_out[player],
                        })

# Execute the extraction script pipeline
player_innings_producer()
print("Flattening completed successfully! File saved as 'player_innigs_flat.csv'.")

df = pd.read_csv('player_innings_flat.csv')
df_sorted = df.sort_values(by='date', ascending=True)
df_sorted.to_csv('sorted_playe_innings.csv', index=False)

