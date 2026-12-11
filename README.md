# Jaffa — Ball-by-Ball Cricket Match Encoder–Decoder & Simulator

**Jaffa** is a deep-learning cricket intelligence engine built on **1,243 IPL matches (2008–2026)**, including the post-2023 **Impact Player** era. Instead of reducing a match to static box-score averages, it reads a match **delivery by delivery**, projects the 1st-innings total, tracks live win probability across both innings, predicts next-ball outcome probabilities, and runs batched Monte Carlo match simulations from Ball 1 or any chase checkpoint.

---

## 1. Challenges We Faced & How We Overcame Them

Building a sequence model for T20 cricket surfaced several real-world ML traps. Here is what went wrong along the way and how each issue was solved:

### 1.1 Administrative Noise in Raw Match JSONs
- **Issue**: Raw Cricsheet match JSONs include match referees, TV/reserve umpires, internal registry hashes, DRS review logs, and post-match awards (`player_of_match`). Leaving these in risks leaking post-hoc information or letting the model memorize irrelevant officials.
- **Fix**: Built [filter_matches.py](file:///home/raaghul/projects/jaffa/filter_matches.py) to strip all administrative metadata while keeping gameplay events, powerplays, targets, and Impact Player `replacements`, sorted chronologically.

### 1.2 Severe Overfitting (`1.41M` Parameters on `207` Matches)
- **Issue**: Initially training a 4-encoder / 4-decoder (`d_model=128`) Transformer exclusively on the `293` post-2023 matches (`207` training matches) gave a `1,413,904`-parameter model trying to learn from just `207` binary match outcomes. Validation win MSE climbed from `0.2565` to `0.5852` (worse than a `0.5` coin flip).
- **Fix**:
  1. Consolidated all **1,243** matches (`2008–2026`) into `matches/` and added a `post_impact_rule` flag so the model learns shared cricket fundamentals across eras while distinguishing Impact Player rules.
  2. Shrunk and regularized the architecture to **`246,229` parameters** (`d_model=64`, 2 encoder + 2 decoder layers, `dropout=0.25`, `weight_decay=1e-2`, cosine learning-rate decay, and early stopping).
  3. Added Bayesian-shrunk rolling player form and batter-vs-bowler matchup stats in [player_stats.py](file:///home/raaghul/projects/jaffa/player_stats.py), so debutants and unseen `<UNK>` players fall back to league priors instead of blank vectors.

### 1.3 Endgame Scoreboard Blindspots & Rain-Shortened (DLS) Matches
- **Issue**: Even when a chase was nearly over, the original single-linear win head only reached `66.3%` accuracy on the final ball and assumed every innings was `120` balls (`34` matches in the dataset are DLS/rain-shortened). Furthermore, a `sigmoid` output naturally saturates around `97–98%` instead of `100%` after a team has already won.
- **Fix**:
  1. Parsed exact DLS `target.overs` via `overs_to_balls` (e.g., `9.2` overs $\to$ `56` balls).
  2. Fed explicit scoreboard math (`runs_needed`, `balls_remaining`, `wickets_in_hand`, `current_rr`, `required_rr`, `rate_diff`) directly into a 2-layer win MLP.
  3. Clamped terminal states cleanly (`100.0%` when `cum_score >= target_runs`; `0.0%` when out of balls/wickets and $\ge 2$ runs short, leaving 1-run ties for Super Overs).
  - **Result**: Held-out test **Win MSE dropped from `0.2554` to `0.1586`**, overall chase win accuracy rose from **`61.5%` to `75.4%`**, and final-ball accuracy jumped from **`66.3%` to `100.0%`**.

### 1.4 Blind Over Changes & Par-Score Context
- **Issue**: At the end of an over or right after a wicket, predicting ball $t+1$ solely from balls $0 \dots t$ left the model guessing which bowler or new batter was stepping up next. In the 1st innings, the model also lacked context on whether `170` was above or below average for that stadium and era.
- **Fix**: Passed strictly **pre-delivery facts** for ball $t+1$ (who is on strike, at the non-striker's end, bowling, over/ball, powerplay status, and rolling matchup stats—never the outcome) into the prediction head, and added prior **venue + era par 1st-innings scores** (`proj_minus_par`), improving 1st-innings score projection MAE to **`19.84 runs`**.

### 1.5 Why `argmax` Only Picks `0` and `1` (Stochasticity of Cricket)
- **Issue**: Under unweighted `argmax` evaluation, rare events (`2, 3/5, 4, 6+, wicket`) showed `0.000` accuracy.
- **Explanation & Fix**: Checking predicted probabilities across `27,982` test deliveries showed the model's average predicted rates (`30.2%` dot, `42.8%` single, `5.8%` double, `11.3%` four, `4.7%` six+, `4.5%` wicket) match real IPL frequencies closely—no single T20 ball has $>35\%$ chance of being a four or a wicket, so `argmax` always selects `0` or `1`. Rather than distorting probabilities with class weights, [simulate_chase.py](file:///home/raaghul/projects/jaffa/simulate_chase.py) **samples** from the full 7-class probability distribution during rollouts.

### 1.6 Slow Sequential Rollouts
- **Issue**: Simulating matches one by one (`batch_size = 1` per ball) spent too much time in Python loop overhead.
- **Fix**: Rewrote the rollout engine as `_rollout_innings_batched`, simulating `num_sims` matches simultaneously as one `(N, T)` tensor batch (e.g., `50` chase rollouts in `~20s`, `30` full-match Ball-1 rollouts in `~48s` on CPU).

---

## 2. How the Model Works (In Plain Terms)

Think of **Jaffa** as an AI cricket analyst watching a match with a notebook of player form and stadium history:

### Step 1 — Pre-Match Notebook (`player_stats.py`)
Before looking at a match, Jaffa checks its historical notebook—built **strictly from earlier training matches** so there is zero peeking into the future:
- **Batter form**: How many innings they've played, their batting average, strike rate, and boundary frequency.
- **Bowler form**: Their economy rate, wickets per 4 overs, dot-ball rate, and whether they usually bowl in the powerplay, middle overs, or death overs.
- **Head-to-head (H2H)**: How this specific batter has fared against this specific bowler in the past.
- **Stadium & Era Par**: What an average 1st-innings score looks like at this ground before vs. after the 2023 Impact Player rule (for example, Wankhede averages `~168` pre-2023 vs. `~186` in `2024+`).

If a player is a brand-new debutant, Jaffa smoothly starts them at league-average expectations instead of `0`.

### Step 2 — Reading Every Delivery (`dataset.py`)
Every ball bowled is turned into a snapshot containing:
- **Who**: Striker, non-striker, bowler, batting team, bowling team, and venue.
- **What just happened**: Runs scored, extras (`wide`, `noball`, `bye`, `legbye`), wicket kind, and whether an Impact Player sub just entered.
- **Game situation & momentum**: Current score, wickets down, balls remaining, chase target, runs scored and wickets lost in the **last 6 and 12 balls**, powerplay status, and toss decision.

### Step 3 — Watching the 1st Innings: The Encoder (`BallByBallSelfAttentionEncoder`)
As the 1st innings unfolds ball by ball, the **Encoder** uses **causal self-attention**: at ball 65, it can look back across balls 1 through 64 to notice patterns (e.g., two quick wickets slowed the scoring rate, or a batter just settled in), while strictly blocking any peek at ball 66+.
From this evolving summary, two heads make live calls:
- **Projected Total Head**: Estimates how many runs are left to be scored (`already_scored + predicted_remaining`), converging smoothly to the exact final score by the end of the 20th over.
- **1st-Innings Win Head**: Compares that projected score against the stadium/era par score to estimate the batting team's chances.

### Step 4 — Watching the Chase: The Cross-Attention Decoder (`ChaseCrossAttentionDecoder`)
When the 2nd innings begins, the **Decoder** has two attention mechanisms at every delivery:
1. **Causal Self-Attention**: Tracks everything that has happened so far in the chase (partnerships, recent collapses, required run rate climbing).
2. **Cross-Attention back to the 1st Innings**: Looks directly into the Encoder's memory of every ball from the 1st innings—comparing how the pitch behaved, how bowlers fared earlier today, and what kind of total is being defended.

### Step 5 — Multi-Task Predictions & Realistic Match Simulation (`InningsEncoderDecoder` & `simulate_chase.py`)
At every ball $t$ of the chase, Jaffa outputs two things:
1. **Next-Ball Outcome Probabilities (7 classes)**: Before ball $t+1$ is bowled, Jaffa combines its chase understanding with *who is facing whom right now* (the upcoming batter, bowler, over, and H2H record) to output probabilities for `0, 1, 2, 3/5, 4, 6+, wicket`.
2. **Live Win Probability**: Combines the Decoder's match feel with exact scoreboard math (`runs needed`, `balls remaining`, `wickets in hand`, `required vs. current run rate`) to output a win percentage from `0.0%` to `100.0%`.

When simulating a match forward (`--mode simulate`), Jaffa repeatedly samples the next ball from those probabilities and advances a realistic cricket engine: rotating strike on odd runs and over ends, enforcing the **4-over limit per bowler**, avoiding consecutive overs by the same bowler, picking phase specialists for powerplay/middle/death overs, modeling wides/no-balls as free extra deliveries, and triggering Impact Player batting substitutes in post-2023 matches.

---

## 3. Benchmark Results (Held-Out 20% Test Suite: `247` Chase Matches)

Evaluated on `data/test_matches.json` (completely unseen during training and vocabulary/stats building):

| Model | 2nd-Inn Win MSE | 2nd-Inn Win Acc | Final-Ball Win Acc | Next-Ball 7-Cls CE | Next-Ball Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM Baseline** | `0.1607` | `76.0%` | `100.0%` | **`1.4558`** | `44.0%` |
| **Transformer (Jaffa)** | `0.1600` | `75.4%` | `100.0%` | `1.4764` | `43.5%` |
| **50/50 Ensemble** | **`0.1537`** | **`76.2%`** | **`100.0%`** | `1.4589` | **`44.1%`** |

- **1st-Innings Projection (Transformer)**: `Total MAE = 19.84 runs`, `Win MSE = 0.2484`, `Win Acc = 51.3%`.
- **Post-Impact Rule Subset (`2023+`, `60` test matches)**: `2nd-Inn Win MSE = 0.1631`, `Win Acc = 75.4%`, `Final-Ball Win Acc = 100.0%`.

---

## 4. Repository Structure

- [filter_matches.py](file:///home/raaghul/projects/jaffa/filter_matches.py) — Strips irrelevant metadata from `matches/*.json`, tags `post_impact_rule`, and writes `data/filtered_matches.json`.
- [player_stats.py](file:///home/raaghul/projects/jaffa/player_stats.py) — Leak-free rolling player form, batter–bowler H2H, bowler phase profiles, and venue–era par scores (`PlayerFormIndex`).
- [dataset.py](file:///home/raaghul/projects/jaffa/dataset.py) — Tokenization, `MatchVocab`, DLS-safe `overs_to_balls`, momentum, `chase_state`, and 1st/2nd-innings dataset pairing.
- [encoder.py](file:///home/raaghul/projects/jaffa/encoder.py) — `BallByBallSelfAttentionEncoder`, `ChaseCrossAttentionDecoder`, and `InningsEncoderDecoder`.
- [split_dataset.py](file:///home/raaghul/projects/jaffa/split_dataset.py) — Reproducible random 80/20 split (`data/train_matches.json` / `data/test_matches.json`).
- [train_encoder.py](file:///home/raaghul/projects/jaffa/train_encoder.py) — Training loop with internal validation split, cosine LR schedule, and early stopping (`data/encoder_decoder_checkpoint.pt`).
- [test_encoder.py](file:///home/raaghul/projects/jaffa/test_encoder.py) — Evaluates the saved checkpoint on the 20% test suite and `2023+` subset.
- [simulate_chase.py](file:///home/raaghul/projects/jaffa/simulate_chase.py) — Full-match trace (`--mode trace`) and batched Monte Carlo simulator from Ball 1 or any chase over (`--mode simulate`).
- [benchmark_lgbm.py](file:///home/raaghul/projects/jaffa/benchmark_lgbm.py) — Head-to-head LightGBM, Transformer, and 50/50 Ensemble evaluation.

---

## 5. Quickstart

### Trace Live Win Probability & 1st-Innings Projection
```bash
.venv/bin/python simulate_chase.py --mode trace --index 0
```

### Run Batched Monte Carlo Simulations
- **From Innings 1, Ball 1 (full match from the toss)**:
  ```bash
  .venv/bin/python simulate_chase.py --mode simulate --from-innings 1 --from-over 0 --num-sims 30 --index 0
  ```
- **From Innings 2, Over 6 (mid-chase)**:
  ```bash
  .venv/bin/python simulate_chase.py --mode simulate --from-innings 2 --from-over 6 --num-sims 50 --index 0
  ```

### Retrain, Evaluate, & Benchmark
```bash
.venv/bin/python filter_matches.py
.venv/bin/python split_dataset.py --train-frac 0.8 --seed 42
.venv/bin/python train_encoder.py --epochs 20 --patience 6 --batch-size 32
.venv/bin/python test_encoder.py
.venv/bin/python benchmark_lgbm.py
```

## 6. FastAPI: First Steps

The foundation has three responsibilities:

1. `inference.py` loads the model and computes results as Python dictionaries.
2. `simulate_chase.py` calls those functions and prints the results in the terminal.
3. `api.py` loads shared resources once and exposes match and inference endpoints.

`simulation.py` holds the batched rollout engine. `match_tensors.py` prepares model
inputs for traces and simulations. `inference.py` keeps the loading and prediction
entry points and re-exports `run_simulation()` so existing imports still work.
`schemas.py` validates simulation inputs. `changes.py` validates and applies one
historical edit before encoding the retained history. `jobs.py` is a placeholder.

### Understand startup

Read `api.py` first. Its `lifespan` function has a `yield` in the middle:

- Before `yield`, it loads the checkpoint, saved vocabulary, player-form index,
  and SQLite match metadata. Missing or invalid files prevent startup.
- While the server runs, these objects live on `app.state`, where routes can reuse them.
- After `yield`, it releases those references during shutdown.

Importing `api.py` does not load the model. `load_model()` calls `model.eval()`;
the prediction functions use `torch.inference_mode()` to disable gradient tracking.

### Run it

Use Python 3.12 and the existing virtual environment:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn api:app --reload
```

Open http://localhost:8000/docs. The schema is at
http://localhost:8000/openapi.json.

| Method | Path | Result |
| :--- | :--- | :--- |
| GET | `/health` | Model readiness and number of indexed matches |
| GET | `/v1/matches?limit=20&offset=0` | Paginated metadata, newest first; optional exact `season` and `team` filters |
| GET | `/v1/matches/{match_id}` | Full historical match JSON |
| GET | `/v1/matches/{match_id}/trace` | Historical predictions for both innings |
| POST | `/v1/simulations` | Simulated scores and chase win probability |

For a simulation, send this JSON body using the interactive docs or an HTTP client:

```json
{
  "match_id": "335982",
  "from_innings": 2,
  "from_over": 6,
  "num_sims": 20,
  "seed": 42
}
```

`from_over=6` means after six completed overs. Simulation counts must be 1–100,
and checkpoints must exist in the selected historical innings. Missing matches
return 404; invalid inputs or matches without two regular innings return 422.
The simulation request waits for the result. Model calls run one at a time in
worker threads, while health and metadata endpoints remain available.

These initial endpoints are for local development. Authentication, CORS, and
background jobs are deferred.

### One what-if change per simulation

Add one optional `change` object to `POST /v1/simulations`. Choose a single change
type. Requests without a change still run an ordinary historical simulation.

To replace one legal delivery with two runs:

```json
{
  "match_id": "335982",
  "from_innings": 2,
  "num_sims": 20,
  "change": {
    "type": "delivery_runs",
    "delivery_index": 61,
    "runs": 2
  }
}
```

`delivery_index` is the one-based index within the innings, including wides and
no-balls. The trace endpoint exposes it for every delivery. Index 61 is not
necessarily cricket notation 10.1, because earlier illegal deliveries also count.
The selected delivery must be legal. Replacement batter runs can be 0, 1, 2, 3,
4, or 6; existing extras and wickets on that delivery are replaced.

To replace a delivery with a wicket, use this `change` object instead:

```json
{
  "type": "delivery_wicket",
  "delivery_index": 61,
  "incoming_batter": "EXACT NAME FROM THIS MATCH"
}
```

The incoming batter is required. Use an exact player name from the match's
`info.players` roster. They must belong to the batting side, must not have already
batted or been dismissed, and must not have been replaced out in the retained
history. This first version models the edited delivery as the striker being
bowled for zero runs. An incoming batter cannot be specified for a tenth wicket,
so that edit is rejected. Returning retired batters and new Impact substitutions
are not part of this change type. Eligibility uses the recorded match squad and
known substitutions; the source data does not separately identify every starting
XI and unused bench player.

For both delivery edits, omit `from_over`: the selected delivery defines the
checkpoint. The simulator rebuilds scoreboard, momentum, player, and chase-state
features after the edited ball, then generates the remaining deliveries.

To select the bowler for the eighth over, retain seven completed overs:

```json
{
  "match_id": "335982",
  "from_innings": 2,
  "from_over": 7,
  "num_sims": 20,
  "change": {
    "type": "next_over_bowler",
    "bowler": "EXACT NAME FROM THE FIELDING SIDE"
  }
}
```

`from_over` is required for bowling changes. The player must be in the fielding
side's recorded roster, must not be replaced out, cannot bowl consecutive overs,
and must have enough quota left for the next over. A completed innings cannot
accept a bowling change. The chosen bowler bowls that whole over, including
extras; later overs use the normal selection logic. Invalid changes return 422.

The response includes `change` and `checkpoint` with the edited score, wickets,
legal-ball count, batters, and current/forced bowler. Original match data is not
modified. Future recorded deliveries do not feed simulation inputs or bowling
selection. Historical results are retained only as comparison metadata.

The defaults use `data/encoder_decoder_checkpoint.pt`, `data/matches.db`, and CPU.
To change them, copy `.env.example` to `.env` and pass `--env-file .env` to Uvicorn.
Relative paths resolve against this repo. Use one worker; each worker would load
its own model. Development reloads restart the server and load resources again.

### Call inference directly

```python
from pathlib import Path
import torch
from inference import load_model, load_match, compute_trace

# Load once; reuse model, vocab, and form_index for subsequent matches.
device = torch.device("cpu")
model, vocab, form_index = load_model(Path("data/encoder_decoder_checkpoint.pt"), device)
match = load_match(Path("data/matches.db"), "335982")
result = compute_trace(model, vocab, form_index, match, device)
print(result["innings2"][-1]["batting_team_win_prob"])
```

`load_match_index()` loads metadata only; `load_match()` fetches one full match.
Traces contain both innings. Each probability refers to that innings' batting
team. Over numbers start at zero; delivery indices start at one and include
illegal deliveries. The final next-ball query uses placeholder players and is
marked `next_ball_query_known=False`. These are historical replay predictions.

### Docker and checks

The Dockerfile is ready for later use. The checkpoint and database are ignored by
Git, so supply them locally before building:

```bash
docker build -t jaffa .
docker run --rm -p 8000:8000 jaffa
```

To run the small set of startup and inference checks:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
```
