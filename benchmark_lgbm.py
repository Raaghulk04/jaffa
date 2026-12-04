"""Benchmark LightGBM vs. the Encoder-Decoder on the exact same 80/20 split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from dataset import (
    InningsChaseDataset,
    MatchVocab,
    load_filtered_matches,
    split_matches_random,
)
from player_stats import PlayerFormIndex


def _flatten_chase_features(
    ds: InningsChaseDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten 2nd-innings sequences into tabular rows for LightGBM."""
    rows_x: list[np.ndarray] = []
    rows_outcome: list[np.ndarray] = []
    rows_win: list[np.ndarray] = []
    is_final_ball: list[np.ndarray] = []
    is_terminal_win: list[np.ndarray] = []
    is_terminal_loss: list[np.ndarray] = []

    for sample in ds.samples:
        dec = sample["dec"]
        nq = sample["next_query"]
        cats = np.column_stack(
            [
                dec["batter_ids"].numpy(),
                dec["non_striker_ids"].numpy(),
                dec["bowler_ids"].numpy(),
                dec["batting_team_ids"].numpy(),
                dec["bowling_team_ids"].numpy(),
                dec["venue_ids"].numpy(),
                dec["extra_type_ids"].numpy(),
                dec["wicket_kind_ids"].numpy(),
                nq["batter_ids"].numpy(),
                nq["bowler_ids"].numpy(),
            ]
        ).astype(np.float32)
        cont = dec["cont_features"].numpy()
        chase = dec["chase_state"].numpy()
        nq_cont = nq["cont_features"].numpy()

        x = np.hstack([cats, cont, chase, nq_cont])
        t2 = x.shape[0]
        fin = np.zeros(t2, dtype=bool)
        fin[-1] = True

        rows_x.append(x)
        rows_outcome.append(sample["target_outcome"].numpy())
        rows_win.append(sample["target_win"].numpy())
        is_final_ball.append(fin)
        is_terminal_win.append(chase[:, 6] > 0.5)
        is_terminal_loss.append(chase[:, 7] > 0.5)

    return (
        np.vstack(rows_x),
        np.concatenate(rows_outcome),
        np.concatenate(rows_win),
        np.concatenate(is_final_ball),
        np.concatenate(is_terminal_win),
        np.concatenate(is_terminal_loss),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark LightGBM against the Transformer on train_matches / test_matches."
    )
    parser.add_argument("--train-data", type=Path, default=Path("data/train_matches.json"))
    parser.add_argument("--test-data", type=Path, default=Path("data/test_matches.json"))
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_suite = load_filtered_matches(args.train_data)
    test_matches = load_filtered_matches(args.test_data)
    fit_matches, val_matches = split_matches_random(
        train_suite, train_frac=1.0 - args.val_frac, seed=args.seed
    )

    vocab = MatchVocab.build(fit_matches)
    form_index = PlayerFormIndex.build(fit_matches)

    fit_ds = InningsChaseDataset(fit_matches, vocab, form_index=form_index)
    val_ds = InningsChaseDataset(val_matches, vocab, form_index=form_index)
    test_ds = InningsChaseDataset(test_matches, vocab, form_index=form_index)

    x_tr, y_out_tr, y_win_tr, _, _, _ = _flatten_chase_features(fit_ds)
    x_va, y_out_va, y_win_va, _, _, _ = _flatten_chase_features(val_ds)
    x_te, y_out_te, y_win_te, fin_te, term_w_te, term_l_te = _flatten_chase_features(test_ds)

    cat_cols = [
        "batter_id",
        "non_striker_id",
        "bowler_id",
        "batting_team_id",
        "bowling_team_id",
        "venue_id",
        "extra_type_id",
        "wicket_kind_id",
        "next_batter_id",
        "next_bowler_id",
    ]
    num_cols = [f"f_{i}" for i in range(x_tr.shape[1] - len(cat_cols))]
    all_cols = cat_cols + num_cols

    def to_df(arr: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(arr, columns=all_cols)
        for c in cat_cols:
            df[c] = df[c].astype("int32").astype("category")
        return df

    df_tr = to_df(x_tr)
    df_va = to_df(x_va)
    df_te = to_df(x_te)

    # 1. LightGBM Chase Win Predictor
    tr_w_mask = y_win_tr >= 0
    va_w_mask = y_win_va >= 0
    te_w_mask = y_win_te >= 0

    win_model = lgb.LGBMRegressor(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        max_cat_threshold=16,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_lambda=5.0,
        n_jobs=4,
        random_state=args.seed,
        verbose=-1,
    )
    win_model.fit(
        df_tr.iloc[tr_w_mask],
        y_win_tr[tr_w_mask],
        eval_set=[(df_va.iloc[va_w_mask], y_win_va[va_w_mask])],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    raw_win_pred = np.clip(win_model.predict(df_te.iloc[te_w_mask]), 0.0, 1.0)
    clamped_win_pred = np.where(
        term_w_te[te_w_mask], 1.0, np.where(term_l_te[te_w_mask], 0.0, raw_win_pred)
    )
    y_win_true = y_win_te[te_w_mask]
    fin_mask = fin_te[te_w_mask]

    win_mse_raw = float(np.mean((raw_win_pred - y_win_true) ** 2))
    win_mse_clamped = float(np.mean((clamped_win_pred - y_win_true) ** 2))
    win_acc = float(np.mean((clamped_win_pred >= 0.5) == (y_win_true >= 0.5)))
    fin_mse = float(np.mean((clamped_win_pred[fin_mask] - y_win_true[fin_mask]) ** 2))
    fin_acc = float(np.mean((clamped_win_pred[fin_mask] >= 0.5) == (y_win_true[fin_mask] >= 0.5)))

    # 2. LightGBM 7-Class Next-Ball Predictor
    tr_o_mask = y_out_tr != -100
    va_o_mask = y_out_va != -100
    te_o_mask = y_out_te != -100

    out_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=7,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_cat_threshold=16,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_lambda=5.0,
        n_jobs=4,
        random_state=args.seed,
        verbose=-1,
    )
    out_model.fit(
        df_tr.iloc[tr_o_mask],
        y_out_tr[tr_o_mask],
        eval_set=[(df_va.iloc[va_o_mask], y_out_va[va_o_mask])],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    out_probs = out_model.predict_proba(df_te.iloc[te_o_mask])
    out_ce = float(log_loss(y_out_te[te_o_mask], out_probs, labels=list(range(7))))
    out_acc = float(np.mean(np.argmax(out_probs, axis=1) == y_out_te[te_o_mask]))

    print(f"LightGBM Benchmark on Test Suite ({len(test_ds)} chase matches)")
    print(f"  2nd-Inn Win: MSE={win_mse_clamped:.4f} (raw={win_mse_raw:.4f}) | Acc={win_acc:.3f}")
    print(f"  Final-ball Win: MSE={fin_mse:.4f} | Acc={fin_acc:.3f}")
    print(f"  Next-Ball 7-class: CE={out_ce:.4f} | Acc={out_acc:.3f}")


if __name__ == "__main__":
    main()
