# Jaffa — Cricket What-If Simulator

Jaffa explores how an IPL match might continue after **one different delivery or
bowling decision**. Select a historical match, choose a point in its innings,
change what happens, and simulate the remaining game to estimate possible totals
and the chasing team's chance of reaching its target.

Examples:

- Change a dot ball at 10.1 into two runs.
- Change that delivery into a wicket and choose an eligible incoming batter.
- After seven completed overs, choose a different bowler for the eighth over.

Jaffa keeps the history before the branch, applies the edit, rebuilds the model
inputs, and generates a new continuation. The recorded future does not drive
that continuation. The original match stays unchanged.

The model also produces historical prediction traces: first-innings projected
totals, win probabilities across both innings, and chase next-ball probabilities.
These traces can power a frontend worm chart. Simulations currently return score
samples, win frequency, and the edited checkpoint; they do **not** return a new
ball-by-ball worm chart or a complete generated scorecard.

This repo contains the model, data preparation, simulator, and FastAPI backend.
The separate `jaffa-web` frontend is a consumer of this API. The current workflow
starts from an existing match record; a builder accepting arbitrary teams, playing
XIs, and a venue is future work. The local data snapshot contains 1,243 matches
from 18 April 2008 through 31 May 2026.

## API at a glance

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check model readiness and the number of indexed matches. |
| GET | `/v1/matches` | Browse metadata, newest first; use `limit`, `offset`, and exact `season`/`team` filters. |
| GET | `/v1/matches/{match_id}` | Retrieve the historical match and its deliveries. |
| GET | `/v1/matches/{match_id}/trace` | Retrieve historical predictions for both innings. |
| POST | `/v1/simulations` | Simulate from an over checkpoint or apply one delivery/bowling change. |

Interactive docs are at `/docs`; the OpenAPI schema is at `/openapi.json`.
Simulation requests wait for their results. Model calls run one at a time; health
and metadata endpoints remain available. Missing matches return 404 and invalid
requests or ineligible changes return 422. Details and inference currently require
two regular innings. See [request examples](#simulation-requests) below.

## Encoder–decoder architecture

The network learns delivery probabilities and match-state estimates. A separate
cricket engine samples those probabilities and advances the game. This distinction
lets the same trained weights support both historical traces and what-if rollouts.

The architecture follows the attention-based encoder–decoder approach introduced
in [Attention Is All You Need](https://papers.neurips.cc/paper/7181-attention-is-all-you-need),
with cricket features and prediction heads implemented in [encoder.py](encoder.py).

```mermaid
flowchart TD
    I1["First-innings delivery features"] --> E1["Delivery embedding"]
    E1 --> ENC["2 causal encoder blocks"]
    ENC --> MEM["First-innings memory: B × T1 × 64"]
    MEM --> H1["First-innings total, win, and next-ball heads"]
    I2["Chase delivery features"] --> E2["Delivery embedding: shared weights"]
    E2 --> DEC["2 decoder blocks: causal self-attention + cross-attention"]
    MEM -->|"cross-attention keys and values"| DEC
    DEC --> H2["Chase win and next-ball heads"]
```

### 1. Capture an innings as an ordered sequence

[dataset.py](dataset.py) converts each recorded delivery into a snapshot **after
that delivery**. At position `t`, the model knows the events through `t` and
predicts the outcome at `t + 1`.

[filter_matches.py](filter_matches.py) prepares the Cricsheet match JSON, removing
administrative fields and post-match awards. The recorded winner remains available
as a training label; it is not included in delivery features. Training pairs the
first two regular innings and excludes Super Over innings.

An innings is therefore a variable-length sequence:

```text
innings = [delivery_1, delivery_2, ..., delivery_T]
```

`T` counts recorded deliveries, including wides and no-balls. Legal-ball count is
tracked separately for overs, remaining balls, and bowling quotas. A nominal
20-over innings can contain more than 120 recorded deliveries.

There are three groups of inputs:

| Input | Contents | Shape in a batch |
| --- | --- | --- |
| Categorical IDs | Striker, non-striker, bowler, batting team, bowling team, venue, innings, extra type, wicket kind | Nine integer tensors, each `(B, T)` |
| Continuous features | Delivery, scoreboard, context, momentum, and historical form | `(B, T, 31)` |
| Explicit scoreboard state | Eight features used by the chase win head and selected first-innings heads | `(B, T, 8)` |

Here `B` is batch size and `T` is the padded delivery count. Encoder and decoder
innings have separate lengths, `T1` and `T2`. Padding masks exclude artificial
padding positions from attention and supervised targets.

The **31 continuous features** are:

| Group | Count | Information captured |
| --- | --- | --- |
| Delivery position and event | 7 | Over, within-over delivery position, batter runs, extras, total runs, wicket flag, Impact replacement flag |
| Scoreboard | 5 | Cumulative score, wickets down, balls remaining, target, runs needed |
| Match context | 3 | Powerplay, toss led to this team batting first, post-2023 rule flag |
| Recent momentum | 4 | Runs and wickets over the last 6 and 12 recorded deliveries |
| Venue/era par | 1 | Prior expected first-innings total for the ground and rule era |
| Player and matchup form | 11 | Four striker features, four bowler features, three batter–bowler head-to-head features |

The form features describe historical batting experience, average, strike rate,
boundary frequency, bowling experience, economy, wicket rate, dot frequency, and
head-to-head experience/scoring/dismissal rate. [player_stats.py](player_stats.py)
builds expanding, smoothed statistics from the fitting partition. Each lookup uses
entries strictly before the match's `(date, match_id)` key. Sparse histories fall
back toward league priors; venue par falls back from ground/era to era to a fixed
prior. This gives an unseen player useful numerical context alongside `<UNK>`.

### 2. Quantify the game state

Numerical features are scaled to keep their magnitudes comparable. For example,
score, target, runs needed, and venue par are divided by 250; wickets down by 10;
balls remaining by 120; and over position by 20. Player features have their own
scales and caps. These are practical scales rather than strict probability bounds:
a total above 250 can produce a feature above 1.

The explicit eight-value scoreboard vector is:

```text
[
  runs_needed / 250,
  balls_remaining / 120,
  wickets_in_hand / 10,
  current_run_rate / 24,
  required_run_rate / 24,
  (current_run_rate - required_run_rate) / 12,
  target_reached,
  chase_failed
]
```

Rate features are capped in the implementation. `target_reached` becomes 1 when
the score meets the target. `chase_failed` becomes 1 when balls or wickets are
exhausted with at least two runs still needed. A tied score is deliberately not
hard-clamped by that flag. In the first innings, chase-specific fields are zero;
balls remaining, wickets in hand, and current rate are still available.

For example, **85/3 after 10 overs, chasing 175**, means 90 runs needed from 60
balls, seven wickets in hand, a current rate of 8.5 and a required rate of 9:

```text
score feature = 85 / 250 = 0.34
scoreboard vector ≈ [0.36, 0.50, 0.70, 0.3542, 0.3750, -0.0417, 0, 0]
```

This is the directly interpretable state. The network also learns a 64-value
context vector for each delivery, which can represent relationships across the
innings that these hand-written features do not fully capture.

### 3. Turn each delivery into a 64-value embedding

`DeliveryEmbedding` uses the same weights for both innings. The saved checkpoint
has the following dimensions:

| Component | Representation |
| --- | --- |
| Striker, non-striker, bowler | Three shared player-table lookups, 16 values each |
| Batting and bowling teams | Two shared team-table lookups, 8 values each |
| Venue | 8 values |
| Innings, extra type, wicket kind | Three embeddings, 4 values each |
| Continuous features | `Linear(31, 16)` followed by GELU |

Concatenation gives **100 values per delivery**. A fusion network maps them to the
model width:

```text
100 → Linear(100, 64) → LayerNorm → GELU → Dropout(0.25) → Linear(64, 64)
    → add learned position embedding → Dropout(0.25)
```

Thus each innings enters attention as `(B, T, 64)`. Learned position embeddings
identify delivery order; the explicit over/ball features also identify cricket
phase. Player IDs are lookup keys, not numerical rankings of player quality.
Vocabulary IDs 0 and 1 are reserved for padding and unknown entities.

The current checkpoint has 246,229 unique parameters, 783 player-table entries,
21 team entries, and 43 venue entries, including reserved IDs. Its saved bundle is
about 7.1 MiB and includes vocabulary and form history as well as model weights.

### 4. Encoder: represent the first innings at every delivery

`BallByBallSelfAttentionEncoder` contains **two pre-normalized Transformer blocks**.
Each block performs:

```text
x → LayerNorm → causal multi-head self-attention → Dropout → add x
  → LayerNorm → Linear(64, 128) → GELU → Dropout
              → Linear(128, 64) → Dropout → residual addition
```

A final LayerNorm follows the two blocks. There are **four attention heads**, each
with 16-dimensional queries, keys, and values. Attention forms weighted mixtures
of permitted delivery representations:

```text
attention(Q, K, V) = softmax(Q Kᵀ / sqrt(16) + mask) V
```

The causal mask blocks positions after `t`, so the first-innings representation
`h_t` depends on deliveries `1…t`. Unlike a bidirectional encoder, it can support
historical projections at every point without exposing later delivery outcomes.
During training, all positions can still be evaluated in one masked forward pass.

The output is the **whole sequence of contextual states**:

```text
H1 = [h_1, h_2, ..., h_T1]       shape: (B, T1, 64)
```

This answers how Jaffa captures an innings: it keeps a learned summary at every
point in its development. A later state can combine evidence from earlier wickets,
scoring patterns, player identities, and explicit scoreboard features. The 64
coordinates are learned; they are not assigned names such as "pitch difficulty"
or "momentum", and the architecture alone does not prove those concepts were
learned accurately.

The encoder also returns a padding-masked mean of these states as
`first_innings_embedding`, shape `(B, 64)`. That is a compact global descriptor.
**The decoder attends to `H1`, not just this pooled vector**, preserving access to
individual stages of the first innings.

### 5. Decoder: relate the chase to its own history and the first innings

`ChaseCrossAttentionDecoder` also has **two blocks**. Each has three sublayers:

1. **Causal self-attention:** relate the current chase state to earlier chase
   deliveries, excluding future chase positions.
2. **Cross-attention:** use the chase representation as the query and the completed
   first-innings sequence `H1` as keys and values.
3. **Feed-forward network:** transform the attended representation through
   `Linear(64, 128) → GELU → Dropout → Linear(128, 64) → Dropout`.

Each sublayer uses pre-LayerNorm and a residual addition. Both attention sublayers
have four heads; a final LayerNorm follows the decoder stack. The output is
`H2`, shape `(B, T2, 64)`.

For example, the representation after chase delivery 70 can use chase deliveries
1–70 and all completed first-innings deliveries. Cross-attention can condition a
chase on the first innings' scoring pattern, rather than only its final total.
There is no explicit weather, dew, or pitch-sensor input; any related information
must be inferred indirectly from the supplied features and deliveries.

When simulating from the first innings, Jaffa finishes generating that innings
first, encodes the generated sequence, then uses that memory for the generated
chase. It does not substitute the actual historical first-innings continuation.

### 6. Prediction heads: turn representations into cricket quantities

The model is also told **who will face the next ball**. A next-delivery query
contains three 16-value player embeddings plus 14 numerical features: over,
within-over position, powerplay, and the 11 player/matchup features. A shared
`Linear(62, 64) → LayerNorm → GELU → Dropout` network embeds this query.

For next-ball prediction, its 64 values are concatenated with the current
64-value innings state. This supplies the incoming batter after a wicket or the
next bowler at an over change, rather than asking the outcome head to guess them.

| Head | Linear-layer dimensions | Output and purpose |
| --- | --- | --- |
| First-innings total | `70 → 32 → 1` | Softplus gives non-negative remaining runs; add current score to obtain projected total. |
| First-innings win | `73 → 64 → 32 → 1` | Sigmoid estimates the batting-first team's win probability using its state, projected score, and par context. |
| First-innings next ball | `128 → 64 → 7` | Seven outcome logits from current state plus next-player query. |
| Chase next ball | `128 → 64 → 7` | Separate outcome head using chase state plus the same query encoder. |
| Chase win | `72 → 64 → 32 → 1` | Sigmoid estimates the chasing team's win probability from the decoder state plus eight explicit scoreboard features. |

Hidden head layers use GELU and dropout; the two win MLPs also use LayerNorm after
their first linear layer. First-innings totals are represented on the `/250` scale
internally and converted back to runs for API traces. At zero balls or wickets
remaining, predicted additional first-innings runs are forced to zero. The chase
win output is forced to 1 when the target is reached and to 0 when `chase_failed`
is set, instead of leaving a learned sigmoid to approximate those known states.

Softmax converts the seven next-ball logits into probabilities for:

```text
0, 1, 2, 3/5, 4, 6+, wicket
```

A delivery with a wicket maps to the wicket class; this is a coarse outcome
representation, not a joint distribution over every possible extras/dismissal
combination. Both innings have next-ball heads; the current trace endpoint exposes
next-ball probabilities for the chase, while simulation uses both heads.

Historical traces use the actual upcoming player identities, without supplying
the upcoming outcome. The final delivery has a placeholder next-player query and
is marked `next_ball_query_known=False`. During simulation, the game engine supplies
player identities from its evolving state and any validated user override.

### 7. Why these layers and dimensions?

| Choice | Reason for using it here |
| --- | --- |
| Embeddings plus numeric projection | Learn entity-specific context while preserving explicit cricket measurements. |
| Shared delivery embeddings | Give the same players, teams, and venues a common representation across innings and reduce duplicated parameters. |
| Causal self-attention | Retain delivery order and access earlier context while respecting the prediction timeline. |
| Cross-attention | Let each chase state consult different parts of the completed first innings. |
| Four heads | Provide multiple learned attention patterns; heads are not manually assigned cricket roles. |
| Width 64, two layers per side | Limit model size for a match corpus of roughly a thousand examples and keep CPU inference practical. |
| Feed-forward width 128 with GELU | Add nonlinear feature interactions after attention, then return to the shared width. |
| Pre-LayerNorm and residual paths | Normalize sublayer inputs and provide direct paths for information and gradients through the stack. |
| Dropout 0.25 | Regularize a relatively small dataset; disabled during inference with `model.eval()`. |
| Separate prediction heads | Share sequence learning while specializing the final mappings for totals, wins, and next-ball events. |

These are design motivations, not an ablation showing each choice is optimal.
The attention implementation uses PyTorch's
[MultiheadAttention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html).

### 8. Training teaches the representations what to preserve

Training pairs the first two regular innings of a match. At every valid delivery,
the targets include the next delivery's outcome, the innings team's eventual win
label, and, for the encoder, the final first-innings score. Next-ball targets are
shifted by one position; the last position has no next-ball label and is ignored.
Padding and unknown result labels are masked out of their corresponding losses.
Win labels use the recorded winner or eliminator when present, whereas rollout
success is defined by reaching the target; ties and Super Overs are a limitation
of comparing these two estimates.

With the default weights, the combined objective is:

```text
loss = chase_next_ball_CE
     + 2.0 × chase_win_MSE
     + 0.5 × first_innings_next_ball_CE
     + 4.0 × normalized_first_innings_total_MSE
     + 1.0 × first_innings_win_MSE
```

Cross-entropy trains the categorical outcome distributions. Squared error trains
score projection and win probability. Multiple objectives encourage the shared
states to retain both local delivery information and match-level context; they
also introduce loss-weight tradeoffs.

[train_encoder.py](train_encoder.py) uses AdamW with default learning rate `5e-4`,
weight decay `1e-2`, cosine learning-rate decay, gradient clipping at norm 1, and
early stopping after six validation epochs without improvement. The default outer
split is random 80/20 with seed 42; 10% of the outer training partition is held
back for internal validation. Vocabulary and form indexes are built only from the
fitting partition. The local files contain 994 outer-training and 249 test records;
247 test matches have two regular innings. See the temporal-evaluation tradeoff
below before treating these scores as future-season performance.

## From an edited innings to simulation results

The simulation pipeline is:

```text
validate request → copy match → retain checkpoint history → apply one edit
→ encode retained innings → reconstruct post-delivery state
→ predict probabilities → sample a delivery → update state → repeat
```

[changes.py](changes.py) applies the edit to a copy. [match_tensors.py](match_tensors.py)
recomputes the features from that edited history. [simulation.py](simulation.py)
then reconstructs the next striker, non-striker, bowling usage, remaining batting
options, score, and legal-ball count. An odd-run edit swaps strike, and an over-end
swap is applied separately. A requested bowler stays assigned through that whole
over, including any wides/no-balls, then normal selection resumes.

Each rollout repeatedly samples from the outcome head; it does not use `argmax`
to deterministically choose the most common event. `num_sims` rollouts run in a
tensor batch, sharing the starting state and then following different sampled
paths. Randomness comes from sampling, not inference-time dropout. A fixed seed
supports reproducibility within the same execution environment.

Two different win estimates exist:

- **Direct neural estimate:** the win head evaluates a supplied history once.
- **Monte Carlo estimate:** simulated target reaches divided by number of rollouts.

They need not agree. For example, 63 successful chases from 100 rollouts gives a
Monte Carlo estimate of 0.63. Finite-sample uncertainty alone is approximately
`sqrt(p × (1-p) / N)`: at `p=0.5`, 100 rollouts have a standard error of 5 percentage
points, roughly ±10 points for a 95% normal approximation. This does not measure
model error or prove a causal effect of a real-world tactical decision.

## Tradeoffs and current boundaries

| Decision | Benefit | Cost or limit |
| --- | --- | --- |
| Compact Transformer | Small checkpoint and manageable fitting/inference cost. | Less capacity; sequential modeling has to earn its complexity against strong tabular baselines. |
| Full first-innings memory | Retains access to the innings' progression during the chase. | Self-attention scales quadratically with sequence length; cross-attention scales with both innings' lengths. |
| Full-prefix autoregressive rollouts | Reuse the same model for arbitrary checkpoints and edits. | Prefix attention is recomputed at each generated delivery; there is no incremental key/value cache. Batched rollouts improve throughput but use more activation memory. |
| Engine-supplied next players | Makes specified batter and bowler changes immediately actionable. | Jaffa does not learn the captain's complete batting-order or bowling policy; automatic choices are heuristics. |
| Engineered scoreboard and smoothed historical form | Supplies arithmetic and useful fallback context on limited data. | Requires maintaining feature definitions and priors; unknown identities still share an `<UNK>` embedding. |
| Seven outcome classes and heuristic extras | Makes next-ball learning and sampling tractable. | Combines rare run values; wides/no-balls use fixed sampling rates. Run-outs, free hits, and Impact usage are not a complete laws-of-cricket simulation. |
| Multiple prediction objectives | Shares learning across local events, score projection, and win estimates. | Loss weights are hand chosen, and improvements in one task need not improve every other task. |
| Explicit terminal rules | Resolves known completed states without sigmoid approximation. | Strong final-ball metrics partly reflect these rules; ties and Super Overs are not fully modeled. |
| Recorded squads for eligibility | Supports named substitutions with the available match data. | The source does not separately identify every starting XI and unused bench player; full active-XI/Impact eligibility is incomplete. |
| One change per request | Gives each scenario a clear branch point and straightforward validation. | Multiple tactical edits and independent custom-match setup require additional state-management work. |
| SQLite plus one loaded CPU model | Keeps local operation simple and avoids reloading weights per request. | The small checkpoint does not imply a small PyTorch runtime or low rollout memory. Requests wait for results and model execution is serialized. |
| Local-development API | Makes the core use case available for frontend integration. | CORS, authentication, usage limits, and durable background jobs remain to be added before a public service. |

**Evaluation scope.** Random match splits cover multiple eras but are not a strict
train-on-the-past, test-on-the-future experiment. Even with prior-only form lookups,
learned model weights can come from matches later in calendar time than a held-out
match. Forward-season validation would be needed to measure that deployment case.

**Interpretation.** These are estimates learned from observational IPL data.
Historical traces condition on known upcoming players; simulations generate their
own future. Neither the architecture nor a higher simulated win rate establishes
that a bowling substitution would causally improve a real match. Direct-head
accuracy also does not establish that long generated rollouts are calibrated.

**Operational and cricket limits.** The learned position table supports 256
recorded deliveries per innings. Longer inputs are rejected, and rollouts stop at
the sequence limit. Normalization and several rules assume six-ball-over T20
cricket; this is not an ODI or Test model. Chase features use recorded shortened
targets when supplied; branching from the first innings does not forecast future
rain or DLS revisions. Super Over innings are excluded. Monte Carlo success means
reaching the target; a tie has no separate simulated result category.

## Previously reported benchmarks

These results are retained from the earlier project README, not rerun as part of
this documentation update. They describe the reported 247-match chase test suite;
metrics stored in the checkpoint are internal-validation metrics and should not
be substituted for these test results. The API serves the Transformer; the
LightGBM and ensemble rows are benchmark alternatives, not API inference modes.

| Model | Chase win MSE ↓ | Chase win accuracy ↑ | Next-ball cross-entropy ↓ | Next-ball top-1 accuracy ↑ |
| --- | --- | --- | --- | --- |
| LightGBM | 0.1607 | 76.0% | 1.4558 | 44.0% |
| Transformer | 0.1600 | 75.4% | 1.4764 | 43.5% |
| 50/50 ensemble | 0.1537 | 76.2% | 1.4589 | 44.1% |

The reported Transformer first-innings projection MAE was **19.84 runs**, and its
first-innings win accuracy was **51.3%**. These are different tasks from chasing
with a known target. MSE measures squared probability error; cross-entropy scores
the distribution assigned to the observed next-ball class. A model that often
predicts singles can have reasonable top-1 accuracy while missing rare events,
which is why Jaffa samples the full distribution during simulation.

## Run locally

Use Python 3.12. Restore `data/encoder_decoder_checkpoint.pt` and `data/matches.db`
before starting: both are ignored by Git, so a fresh checkout does not contain
these serving artifacts.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn api:app --reload
```

Open http://localhost:8000/docs. To override the defaults, copy `.env.example` to
`.env` and pass `--env-file .env` to Uvicorn.

| Setting | Default |
| --- | --- |
| `JAFFA_CHECKPOINT_PATH` | `data/encoder_decoder_checkpoint.pt` |
| `JAFFA_MATCHES_PATH` | `data/matches.db` |
| `JAFFA_DEVICE` | `cpu` |

Relative artifact paths resolve against the directory containing `api.py`. Startup
loads the model, vocabulary, form index, and match metadata once per process.
Full match JSON is fetched through short-lived read-only SQLite connections.
`model.eval()` and `torch.inference_mode()` are used for inference. Use one Uvicorn
worker for this local version; each worker or development reload loads its own
resources. Browser calls from a different origin need CORS or a frontend proxy.

### Simulation requests

An unchanged chase simulation after six completed overs:

```json
{
  "match_id": "335982",
  "from_innings": 2,
  "from_over": 6,
  "num_sims": 20,
  "seed": 42
}
```

One optional `change` object is allowed. `num_sims` must be 1–100. For delivery
edits, omit `from_over`: the selected delivery defines the checkpoint.
`delivery_index` is one-based within the innings and includes illegal deliveries;
use the index exposed by the trace endpoint rather than interpreting it as 10.1.
The selected delivery itself must be legal.

| Change | Example `change` object | Behavior |
| --- | --- | --- |
| Replace runs | `{"type":"delivery_runs","delivery_index":61,"runs":2}` | Replace the ball's outcome with 0, 1, 2, 3, 4, or 6 batter runs, removing its previous extras and wickets. |
| Replace with wicket | `{"type":"delivery_wicket","delivery_index":61,"incoming_batter":"EXACT NAME"}` | Dismiss the striker as bowled for zero runs and select the incoming batter. |
| Next-over bowler | `{"type":"next_over_bowler","bowler":"EXACT NAME"}` | Also supply `from_over`; 7 means the chosen player bowls the eighth over. |

Use exact names from the match's `info.players` roster. An incoming batter is
mandatory for a wicket edit and must be an unused batting-side member who has not
been dismissed or replaced out. A tenth-wicket edit is rejected because no
incoming batter can enter. Returning retired batters and new Impact substitutions
are outside this change type. A selected bowler must be a fielding-side member,
not replaced out, with sufficient quota and no consecutive overs. Bowling changes
require an existing completed-over checkpoint and an innings that can continue.

The response includes the applied `change`, a `checkpoint` containing score,
wickets, legal balls, batters, and current/forced bowler, plus `inn1_scores`,
`inn2_scores`, `team2_win_prob`, and elapsed time. In traces, win probabilities
refer to the batting team in each innings: team 1 in the first innings and team 2
in the chase. Convert to one team's perspective before plotting a continuous
whole-match win-probability chart.

Unchanged simulations currently start at whole-over boundaries. An unchanged
baseline at the exact same arbitrary delivery as an edit is not yet exposed, so
avoid presenting a direct neural historical estimate and an edited Monte Carlo
estimate as a controlled comparison of the same estimator.

### CLI, tests, and Docker

The CLI still supports historical JSON files:

```bash
.venv/bin/python simulate_chase.py --mode trace --index 0
.venv/bin/python simulate_chase.py --mode simulate --from-innings 1 --from-over 0 --num-sims 30 --index 0
.venv/bin/python simulate_chase.py --mode simulate --from-innings 2 --from-over 6 --num-sims 50 --index 0
```

Run checks and build the CPU serving image with the artifacts present:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m unittest discover -s tests -v
docker build -t jaffa .
docker run --rm -p 8000:8000 jaffa
```

Tests cover API inputs, wicket/bowler eligibility, strike changes, rebuilding edited
features, and independence from recorded future deliveries. Real-checkpoint tests
run when their local artifacts are present. The image runs as a non-root user and
excludes raw matches, training data, virtual environments, and `.env`.

To prepare data, retrain, or reproduce evaluations:

```bash
.venv/bin/python filter_matches.py
.venv/bin/python split_dataset.py --train-frac 0.8 --seed 42
.venv/bin/python train_encoder.py --epochs 20 --patience 6 --batch-size 32
.venv/bin/python test_encoder.py
.venv/bin/python benchmark_lgbm.py
```

`requirements.txt` covers serving dependencies. The optional benchmark also uses
LightGBM, NumPy, pandas, and scikit-learn. The existing local database builder is
`data/build_db.py`; because it is under ignored `data/`, it is not supplied by a
fresh checkout. Provision the database separately until that utility is packaged.

## Where to read the code

| Start here | What it explains |
| --- | --- |
| [encoder.py](encoder.py), `InningsEncoderDecoder` and `forward()` | How all components connect and produce predictions. Then read `DeliveryEmbedding`, the encoder/decoder blocks, and `compute_loss()`. |
| [dataset.py](dataset.py), `encode_innings_sequence()` | Exactly how a delivery becomes IDs, 31 features, eight scoreboard values, and next-delivery targets. |
| [player_stats.py](player_stats.py), `PlayerFormIndex` | Prior-only form, matchup, venue, and era statistics and their fallback values. |
| [match_tensors.py](match_tensors.py) | Batch construction for a complete historical trace or a retained innings prefix. |
| [changes.py](changes.py), `prepare_scenario()` | Selecting the branch, validating players, and editing a private match history. |
| [simulation.py](simulation.py), `run_simulation()` | State reconstruction, forced bowling, sampling, strike rotation, and batched rollouts. |
| [schemas.py](schemas.py) and [api.py](api.py) | Request validation, resource lifecycle, and HTTP endpoints. |
| [inference.py](inference.py) and [simulate_chase.py](simulate_chase.py) | Resource loading and historical traces, followed by CLI formatting. |
| [train_encoder.py](train_encoder.py), [test_encoder.py](test_encoder.py), [benchmark_lgbm.py](benchmark_lgbm.py) | Fitting, evaluation, and comparison with a tabular baseline. |

If you read only one file to understand the model itself, start with
**`InningsEncoderDecoder.forward()` in [encoder.py](encoder.py)**.
