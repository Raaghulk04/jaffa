import json
import csv
import os

def extract_flat_innings(dataset_path, output_path):
    print(f"Loading {dataset_path}...")
    with open(dataset_path, 'r') as f:
        matches = json.load(f)
    
    print(f"Loaded {len(matches)} matches. Processing innings...")
    
    fieldnames = [
        "player_name", "match_id", "date", "opponent", "venue", 
        "batting_team", "innings_number", "batting_position", 
        "runs", "balls", "is_out"
    ]
    
    row_count = 0
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        
        for idx, match in enumerate(matches):
            info = match.get("info", {})
            innings_list = match.get("innings", [])
            
            # Match date
            dates = info.get("dates", [])
            match_date = dates[0] if dates else "unknown"
            
            # Match venue
            venue = info.get("venue", "unknown")
            
            # Match unique ID (fallback to index if not present)
            match_id = info.get("match_type_number") or f"match_{idx}"
            
            # Teams playing
            teams = info.get("teams", [])
            
            # Process each innings
            for inn_idx, innings in enumerate(innings_list):
                batting_team = innings.get("team")
                
                # Identify opponent
                opponent = None
                if teams:
                    for t in teams:
                        if t != batting_team:
                            opponent = t
                            break
                if not opponent:
                    opponent = "unknown"
                
                # Track batter order and stats for this innings
                batters_order = []
                batter_runs = {}
                batter_balls = {}
                batter_out = {}
                
                overs = innings.get("overs", [])
                for over_data in overs:
                    deliveries = over_data.get("deliveries", [])
                    for delivery in deliveries:
                        batter = delivery.get("batter")
                        non_striker = delivery.get("non_striker")
                        
                        # Add players to batters_order in order of appearance
                        for p in [batter, non_striker]:
                            if p and p not in batters_order:
                                batters_order.append(p)
                                batter_runs[p] = 0
                                batter_balls[p] = 0
                                batter_out[p] = 0
                        
                        # Track runs and balls faced
                        runs_data = delivery.get("runs", {})
                        b_runs = runs_data.get("batter", 0)
                        if batter:
                            batter_runs[batter] += b_runs
                            
                            # Wide balls do not count as balls faced by the batter
                            extras = delivery.get("extras", {})
                            is_wide = "wides" in extras
                            if not is_wide:
                                batter_balls[batter] += 1
                        
                        # Track wickets / dismissals
                        if "wickets" in delivery:
                            for wicket in delivery["wickets"]:
                                out_player = wicket.get("player_out")
                                if out_player:
                                    # Fallback: if player wasn't registered, add them
                                    if out_player not in batters_order:
                                        batters_order.append(out_player)
                                        batter_runs[out_player] = 0
                                        batter_balls[out_player] = 0
                                    batter_out[out_player] = 1
                
                # Write rows for players who actually batted in this innings
                for pos, player in enumerate(batters_order):
                    runs = batter_runs.get(player, 0)
                    balls = batter_balls.get(player, 0)
                    is_out = batter_out.get(player, 0)
                    
                    # Only save players who faced a ball, scored runs, or were dismissed (e.g. run out)
                    if balls > 0 or runs > 0 or is_out == 1:
                        writer.writerow({
                            "player_name": player,
                            "match_id": match_id,
                            "date": match_date,
                            "opponent": opponent,
                            "venue": venue,
                            "batting_team": batting_team,
                            "innings_number": inn_idx + 1,
                            "batting_position": pos + 1,
                            "runs": runs,
                            "balls": balls,
                            "is_out": is_out
                        })
                        row_count += 1
                        
        print(f"Extraction complete! Saved {row_count} player-innings rows to {output_path}.")

if __name__ == "__main__":
    extract_flat_innings("dataset.json", "player_innings_flat.csv")
