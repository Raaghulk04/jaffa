# AI Model Plan: Predicting Cricket Player Runs

This document outlines a step-by-step plan to build a machine learning model that predicts how many runs a cricket player will score in their next match, using the matches in [dataset.json](file:///home/raaghul/projects/jaffa/dataset.json).

---

## 1. Pipeline Overview
To predict a player's runs in their next match, we need to convert the match-level nested JSON data into a chronological, tabular player-performance dataset. 

```mermaid
graph TD
    A["dataset.json"] --> B["Data Extraction (create flat player-game rows)"]
    B --> C["Chronological Sorting (by date per player)"]
    C --> D["Feature Engineering (rolling averages, opponent & venue splits)"]
    D --> E["Model Training & Tuning (XGBoost / LightGBM)"]
    E --> F["Time-Based Evaluation (Test set on latest matches)"]
```

---

## 2. Step-by-Step Implementation

### Step 1: Preprocessing & Data Extraction
Convert [dataset.json](file:///home/raaghul/projects/jaffa/dataset.json) from match-by-match format to a flat, tabular CSV structure where each row represents a single player's performance in a single match.

For each match:
1. Parse metadata: `date`, `venue`, `teams` (batting team and fielding team).
2. For each innings, traverse the `deliveries` list:
   - Map every batter to their runs scored, balls faced, and batting position (derived from order of appearance).
   - Note if they were out or remained not out (to calculate batting averages correctly).
3. Export to a flat file: `player_innings_flat.csv`.

---

### Step 2: Feature Engineering (The Core)
Since we want to predict performance in the *next* match, we must create **lagged and rolling features** based strictly on matches prior to that date to prevent data leakage.

| Feature Type | Description | Purpose |
| :--- | :--- | :--- |
| **Player Form** | Rolling average runs, strike rate, and balls faced (last 3, 5, 10 matches). | Capture current form and consistency. |
| **Opponent Split** | Player's career average runs and strike rate against the specific opponent. | Measure player compatibility against opponent bowling/fielding style. |
| **Venue Split** | Player's career average runs and strike rate at this venue. | Account for ground-specific performance (pitch behavior, boundary sizes). |
| **Innings Type** | Batting 1st vs. Batting 2nd (toss/innings match state). | Target differences in pressure and chase dynamics. |
| **Player Role** | Average batting position (e.g., opener, middle-order). | Higher batting order generally correlates with more runs. |

---

### Step 3: Model Selection & Training
Since cricket scores can be highly volatile (e.g., duck vs. century), we should test multiple algorithms to find the most robust:

1. **Baseline**: Historical rolling average (e.g., last 5 games). If a machine learning model cannot beat this, it is not useful.
2. **Linear Regression / Ridge**: Good for checking simple linear feature weights.
3. **Gradient Boosted Decision Trees (XGBoost / LightGBM)**: Typically the best performer for tabular data and handles non-linear interactions well (e.g., interaction between player role, venue, and opponent).

---

### Step 4: Validation Strategy
We must use a **Time-Based Split** rather than a random train/test split. 
- **Training Set**: Matches played prior to a cutoff date (e.g., before Jan 1, 2023).
- **Test Set**: Matches played after the cutoff date.
- **Why?** Random splits leak future player form into past predictions. We must evaluate the model exactly how it would be used in production: predicting future games using only past data.

---

### Step 5: Evaluation Metrics
We will evaluate regression performance using:
- **Mean Absolute Error (MAE)**: Average absolute difference between predicted and actual runs.
- **Root Mean Squared Error (RMSE)**: Penalizes larger prediction errors more heavily.

---

## 3. Recommended Tech Stack
- **Languages**: Python
- **Libraries**:
  - `pandas` & `numpy` (for data manipulation and rolling aggregates)
  - `scikit-learn` (for data splitting, baseline models, metrics)
  - `xgboost` or `lightgbm` (for the predictive model)

---

## 4. Next Actions
If you agree with this approach, I can help you build the scripts:
1. Write a script `extract_features.py` to flatten the JSON and engineer the rolling statistics.
2. Write a script `train_model.py` to train and evaluate the regression models.
