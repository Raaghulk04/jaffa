import os
import argparse
import joblib
import pandas as pd
import numpy as np
import lightgbm as lgb

MODEL_PATH = "model.pkl"
DATA_PATH = "final_player_innings.csv"

def train_and_save_model(df_history):
    """
    Trains a LightGBM model on the historical player innings data
    and caches the trained model, features list, and categorical levels.
    """
    print("Model file 'model.pkl' not found. Training model on history data...")
    # Clean and sort
    df = df_history.sort_values(by=['player_name', 'date']).reset_index(drop=True)
    
    # Feature Engineering
    df['career_innings'] = df.groupby('player_name').cumcount()
    
    # Shifted cumulative statistics
    df['cum_runs'] = df.groupby('player_name')['runs'].shift(1).cumsum()
    df['cum_balls'] = df.groupby('player_name')['balls'].shift(1).cumsum()
    df['cum_outs'] = df.groupby('player_name')['is_out'].shift(1).cumsum()
    df['career_batting_avg'] = df['cum_runs'] / df['cum_outs'].replace(0, 1)
    df['career_strike_rate'] = (df['cum_runs'] / df['cum_balls'].replace(0, 1)) * 100

    # Rolling statistics
    df['runs_roll_avg_3'] = df.groupby('player_name')['runs'].transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    df['runs_roll_avg_5'] = df.groupby('player_name')['runs'].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    df['runs_roll_avg_10'] = df.groupby('player_name')['runs'].transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    df['runs_roll_std_5'] = df.groupby('player_name')['runs'].transform(lambda x: x.shift(1).rolling(5, min_periods=3).std())

    # Opponent & Venue split averages with K=5 Bayesian smoothing
    K = 5
    df['player_opponent_cum_runs'] = df.groupby(['player_name', 'opponent'])['runs'].shift(1).cumsum()
    df['player_opponent_cum_outs'] = df.groupby(['player_name', 'opponent'])['is_out'].shift(1).cumsum()
    df['player_opponent_avg'] = (df['player_opponent_cum_runs'].fillna(0) + K * df['career_batting_avg'].fillna(0)) / (df['player_opponent_cum_outs'].fillna(0) + K)

    df['player_venue_cum_runs'] = df.groupby(['player_name', 'venue'])['runs'].shift(1).cumsum()
    df['player_venue_cum_outs'] = df.groupby(['player_name', 'venue'])['is_out'].shift(1).cumsum()
    df['player_venue_avg'] = (df['player_venue_cum_runs'].fillna(0) + K * df['career_batting_avg'].fillna(0)) / (df['player_venue_cum_outs'].fillna(0) + K)

    # Filter out debutants (require at least 5 games of history)
    df_model = df[df['career_innings'] >= 5].copy()
    df_model['runs_roll_std_5'] = df_model['runs_roll_std_5'].fillna(0)

    # Categorical dtypes
    for col in ['opponent', 'venue', 'batting_team']:
        df_model[col] = df_model[col].astype('category')

    features = [
        'runs_roll_avg_3', 'runs_roll_avg_5', 'runs_roll_avg_10', 'runs_roll_std_5',
        'career_batting_avg', 'career_strike_rate', 'career_innings',
        'player_opponent_avg', 'player_venue_avg',
        'batting_position', 'innings_number',
        'opponent', 'venue', 'batting_team'
    ]
    
    X = df_model[features]
    y = df_model['runs']
    
    # Train
    model = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        random_state=42,
        verbosity=-1
    )
    model.fit(X, y)
    
    # Store category codes structure to ensure predictions align with training codes
    cat_references = {col: X[col].cat.categories for col in ['opponent', 'venue', 'batting_team']}
    
    joblib.dump((model, features, cat_references), MODEL_PATH)
    print(f"Model and categories successfully saved to '{MODEL_PATH}'.")
    return model, features, cat_references

def predict_runs(player_name, opponent, venue, batting_position, innings_number, df_history, model, features, cat_references):
    # Fetch player's chronological history
    p_hist = df_history[df_history['player_name'] == player_name].sort_values(by='date')
    if len(p_hist) < 5:
        raise ValueError(f"Player '{player_name}' has played only {len(p_hist)} games. Debutants (players with < 5 games) are excluded.")
        
    # Extract current career experience
    career_innings = len(p_hist)
    cum_runs = p_hist['runs'].sum()
    cum_balls = p_hist['balls'].sum()
    cum_outs = p_hist['is_out'].sum()
    
    career_batting_avg = cum_runs / max(1, cum_outs)
    career_strike_rate = (cum_runs / max(1, cum_balls)) * 100
    
    # Calculate current form features
    runs_roll_avg_3 = p_hist['runs'].tail(3).mean()
    runs_roll_avg_5 = p_hist['runs'].tail(5).mean()
    runs_roll_avg_10 = p_hist['runs'].tail(10).mean()
    
    runs_roll_std_5 = p_hist['runs'].tail(5).std()
    if pd.isna(runs_roll_std_5):
         runs_roll_std_5 = 0.0
         
    # Calculate smoothed matchup statistics (K=5)
    opp_hist = p_hist[p_hist['opponent'] == opponent]
    opp_runs = opp_hist['runs'].sum()
    opp_outs = opp_hist['is_out'].sum()
    player_opponent_avg = (opp_runs + 5 * career_batting_avg) / (opp_outs + 5)
    
    ven_hist = p_hist[p_hist['venue'] == venue]
    ven_runs = ven_hist['runs'].sum()
    ven_outs = ven_hist['is_out'].sum()
    player_venue_avg = (ven_runs + 5 * career_batting_avg) / (ven_outs + 5)
    
    # Extract team context
    batting_team = p_hist['batting_team'].iloc[-1]
    
    # Construct 1-row inference DataFrame
    input_data = pd.DataFrame([{
        'runs_roll_avg_3': runs_roll_avg_3,
        'runs_roll_avg_5': runs_roll_avg_5,
        'runs_roll_avg_10': runs_roll_avg_10,
        'runs_roll_std_5': runs_roll_std_5,
        'career_batting_avg': career_batting_avg,
        'career_strike_rate': career_strike_rate,
        'career_innings': career_innings,
        'player_opponent_avg': player_opponent_avg,
        'player_venue_avg': player_venue_avg,
        'batting_position': batting_position,
        'innings_number': innings_number,
        'opponent': opponent,
        'venue': venue,
        'batting_team': batting_team
    }])
    
    # Align categorical levels
    for col in ['opponent', 'venue', 'batting_team']:
        input_data[col] = pd.Categorical(input_data[col], categories=cat_references[col])
        
    # Predict runs
    prediction = model.predict(input_data[features])
    return prediction[0]

def main():
    parser = argparse.ArgumentParser(description="Predict cricket player runs in their next match.")
    parser.add_argument("player_name", type=str, help="Name of the player")
    parser.add_argument("opponent", type=str, help="Opponent team name")
    parser.add_argument("venue", type=str, help="Match venue")
    parser.add_argument("batting_position", type=int, help="Expected batting position (1-11)")
    parser.add_argument("innings_number", type=int, help="Innings number (1 or 2)")
    args = parser.parse_args()
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Historical data file '{DATA_PATH}' not found in current directory.")
        return
        
    df_history = pd.read_csv(DATA_PATH)
    df_history['date'] = pd.to_datetime(df_history['date'])
    
    # Check if player exists in dataset
    if args.player_name not in df_history['player_name'].values:
        print(f"Error: Player '{args.player_name}' not found in history database.")
        return

    # Load or train model
    if not os.path.exists(MODEL_PATH):
        model, features, cat_references = train_and_save_model(df_history)
    else:
        model, features, cat_references = joblib.load(MODEL_PATH)
        
    try:
        predicted = predict_runs(
            args.player_name, 
            args.opponent, 
            args.venue, 
            args.batting_position, 
            args.innings_number, 
            df_history, 
            model, 
            features, 
            cat_references
        )
        print(f"\nPrediction for {args.player_name} vs {args.opponent} at '{args.venue}':")
        print(f"-> Predicted Runs: {predicted:.2f}")
    except ValueError as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    main()
