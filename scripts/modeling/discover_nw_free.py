import argparse
from pathlib import Path
import time
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# all 25 non gold gameplay columns from clean_player_ticks_parquet
CANDIDATE_COLS = [
    "player_kills",
    "player_deaths",
    "player_assists",
    "creep_kills",
    "neutral_kills",
    "creep_damage",
    "player_damage",
    "neutral_damage",
    "boss_damage",
    "player_denies",
    "player_healing",
    "self_healing",
    "player_damage_taken",
    "shots_hit",
    "shots_missed",
    "hero_bullets_hit",
    "hero_bullets_hit_crit",
    "damage_mitigated",
    "player_barriering",
    "teammate_healing",
    "teammate_barriering",
    "bullet_kills",
    "melee_kills",
    "ability_kills",
    "headshot_kills",
]

META_COLS = ["match_id", "team", "player_slot", "stat_time_stamp_s", "winning_team"]
ANCHOR_TIMESTAMPS = [360, 900, 1800, 2700]  # 6m 15m 30m 45m


def fmt_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, rem = divmod(seconds, 60)
    return f"{int(mins)}m {rem:.1f}s"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def build_discovery_panel(
    files: list[str],
    anchor_ts: list[int],
    max_nw_gap_pct: float | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    raw_cols = ["player_net_worth"] + CANDIDATE_COLS

    player_dedup_aggs = [
        pl.col("winning_team").first().alias("winning_team"),
        *[pl.col(c).max().fill_null(0).cast(pl.Float32).alias(c) for c in raw_cols],
    ]
    team_sum_aggs = [
        pl.len().alias("n_players"),
        pl.col("winning_team").first().alias("winning_team"),
        *[pl.col(c).sum().cast(pl.Float32).alias(c) for c in raw_cols],
    ]

    team_totals = (
        pl.scan_parquet(files)
        .select(META_COLS + raw_cols)
        .filter(
            pl.col("match_id").is_not_null()
            & pl.col("team").is_in(["Team0", "Team1"])
            & pl.col("winning_team").is_in(["Team0", "Team1"])
            & pl.col("stat_time_stamp_s").is_not_null()
        )
        .group_by(["match_id", "team", "player_slot", "stat_time_stamp_s"])
        .agg(player_dedup_aggs)
        .group_by(["match_id", "stat_time_stamp_s", "team"])
        .agg(team_sum_aggs)
        .collect(engine="streaming")
    )

    # compute match end and interval deltas before filtering down to anchor ticks
    team_totals = (
        team_totals.sort(["match_id", "team", "stat_time_stamp_s"])
        .with_columns([
            pl.col("stat_time_stamp_s").max().over("match_id").alias("match_max_ts"),
            *[
                pl.col(c)
                .diff()
                .over(["match_id", "team"])
                .fill_null(pl.col(c))
                .clip(lower_bound=0.0)
                .cast(pl.Float32)
                .alias(f"d_{c}")
                for c in CANDIDATE_COLS
            ],
        ])
        .filter(
            pl.col("stat_time_stamp_s").is_in(anchor_ts)
            & (pl.col("stat_time_stamp_s") < pl.col("match_max_ts"))
        )
        .drop("match_max_ts")
    )

    team0_df = team_totals.filter(pl.col("team") == "Team0").drop("team")
    team1_df = team_totals.filter(pl.col("team") == "Team1").drop(["team", "winning_team"])

    t0_rename = {
        c: f"t0_{c}"
        for c in team0_df.columns
        if c not in {"match_id", "stat_time_stamp_s", "winning_team"}
    }
    t1_rename = {
        c: f"t1_{c}"
        for c in team1_df.columns
        if c not in {"match_id", "stat_time_stamp_s"}
    }

    diff_exprs = [
        (pl.col("t0_player_net_worth") - pl.col("t1_player_net_worth")).cast(pl.Float32).alias("nw_diff"),
        (
            (pl.col("t0_player_net_worth") - pl.col("t1_player_net_worth")).abs()
            / ((pl.col("t0_player_net_worth") + pl.col("t1_player_net_worth")) / 2.0 + 1.0)
        ).cast(pl.Float32).alias("nw_gap_pct"),
    ]
    feature_cols = []
    for c in CANDIDATE_COLS:
        cum_name = f"{c}_cum"
        delta_name = f"{c}_delta"
        diff_exprs.append((pl.col(f"t0_{c}") - pl.col(f"t1_{c}")).cast(pl.Float32).alias(cum_name))
        diff_exprs.append((pl.col(f"t0_d_{c}") - pl.col(f"t1_d_{c}")).cast(pl.Float32).alias(delta_name))
        feature_cols.extend([cum_name, delta_name])

    panel = (
        team0_df.rename(t0_rename)
        .join(team1_df.rename(t1_rename), on=["match_id", "stat_time_stamp_s"], how="inner")
        .filter((pl.col("t0_n_players") == 6) & (pl.col("t1_n_players") == 6))
        .with_columns([
            (pl.col("winning_team") == "Team0").cast(pl.Int8).alias("team0_won"),
            *diff_exprs,
        ])
    )

    if max_nw_gap_pct is not None:
        panel = panel.filter(pl.col("nw_gap_pct") <= max_nw_gap_pct)

    return panel.select(["stat_time_stamp_s", "team0_won", "nw_diff"] + feature_cols), feature_cols


def oof_nw_margins(
    nw_train: np.ndarray,
    y_train: np.ndarray,
    nw_val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # 3 fold oof margins on train so residual model cannot overfit nw init score
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 100,
        "verbose": -1,
        "seed": 42,
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    train_margins = np.zeros(len(y_train), dtype=np.float64)

    for tr_idx, va_idx in cv.split(nw_train, y_train):
        dtr = lgb.Dataset(nw_train[tr_idx], label=y_train[tr_idx])
        bst = lgb.train(params, dtr, num_boost_round=60)
        train_margins[va_idx] = bst.predict(nw_train[va_idx], raw_score=True)

    bst_full = lgb.train(params, lgb.Dataset(nw_train, label=y_train), num_boost_round=60)
    val_margins = bst_full.predict(nw_val, raw_score=True)
    return train_margins, val_margins


def perm_logloss_drop(
    bst: lgb.Booster,
    X_val: np.ndarray,
    y_val: np.ndarray,
    init_val: np.ndarray | None,
    max_rows: int = 40_000,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    if len(y_val) > max_rows:
        idx = rng.choice(len(y_val), size=max_rows, replace=False)
        X_sub = X_val[idx].copy()
        y_sub = y_val[idx]
        init_sub = init_val[idx] if init_val is not None else None
    else:
        X_sub = X_val.copy()
        y_sub = y_val
        init_sub = init_val

    base_margin = bst.predict(X_sub, raw_score=True)
    if init_sub is not None:
        base_margin = base_margin + init_sub
    base_ll = log_loss(y_sub, sigmoid(base_margin))

    drops = np.zeros(X_sub.shape[1], dtype=np.float64)
    for j in range(X_sub.shape[1]):
        saved = X_sub[:, j].copy()
        rng.shuffle(X_sub[:, j])
        margin = bst.predict(X_sub, raw_score=True)
        if init_sub is not None:
            margin = margin + init_sub
        drops[j] = log_loss(y_sub, sigmoid(margin)) - base_ll
        X_sub[:, j] = saved
    return drops


def screen_timestamp(
    tick_df: pl.DataFrame,
    feature_cols: list[str],
    max_nw_corr: float | None,
    top_k: int,
) -> None:
    # spearman correlation of each feature with nw_diff
    corr_row = tick_df.select([
        pl.corr(c, "nw_diff", method="spearman").alias(c)
        for c in feature_cols
    ]).row(0, named=True)

    if max_nw_corr is not None:
        kept_cols = [c for c in feature_cols if abs(corr_row[c] or 0.0) <= max_nw_corr]
        dropped_n = len(feature_cols) - len(kept_cols)
    else:
        kept_cols = feature_cols
        dropped_n = 0

    X_nw = tick_df.select(["nw_diff"]).to_numpy()
    X_all = tick_df.select(kept_cols).to_numpy()
    y = tick_df["team0_won"].to_numpy()

    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)

    nw_tr_margin, nw_va_margin = oof_nw_margins(X_nw[tr_idx], y[tr_idx], X_nw[va_idx])
    nw_probs = sigmoid(nw_va_margin)
    nw_auc = roc_auc_score(y[va_idx], nw_probs)
    nw_ll = log_loss(y[va_idx], nw_probs)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.04,
        "num_leaves": 31,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "lambda_l2": 2.0,
        "verbose": -1,
        "seed": 42,
    }

    # kitchen sink nw free model
    dtr_free = lgb.Dataset(X_all[tr_idx], label=y[tr_idx], feature_name=kept_cols)
    dva_free = lgb.Dataset(X_all[va_idx], label=y[va_idx], reference=dtr_free)
    bst_free = lgb.train(
        params,
        dtr_free,
        num_boost_round=250,
        valid_sets=[dva_free],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    free_probs = sigmoid(bst_free.predict(X_all[va_idx], raw_score=True))
    free_auc = roc_auc_score(y[va_idx], free_probs)
    free_ll = log_loss(y[va_idx], free_probs)

    # residual model trained on top of nw_diff log odds
    dtr_res = lgb.Dataset(
        X_all[tr_idx], label=y[tr_idx], init_score=nw_tr_margin, feature_name=kept_cols
    )
    dva_res = lgb.Dataset(
        X_all[va_idx], label=y[va_idx], init_score=nw_va_margin, reference=dtr_res
    )
    bst_res = lgb.train(
        params,
        dtr_res,
        num_boost_round=250,
        valid_sets=[dva_res],
        callbacks=[lgb.early_stopping(25, verbose=False)],
    )
    res_probs = sigmoid(nw_va_margin + bst_res.predict(X_all[va_idx], raw_score=True))
    res_auc = roc_auc_score(y[va_idx], res_probs)
    res_ll = log_loss(y[va_idx], res_probs)

    # permutation log loss drop on both models
    free_perm = perm_logloss_drop(bst_free, X_all[va_idx], y[va_idx], init_val=None)
    res_perm = perm_logloss_drop(bst_res, X_all[va_idx], y[va_idx], init_val=nw_va_margin)

    free_gain = bst_free.feature_importance(importance_type="gain")
    free_gain_pct = 100.0 * free_gain / (free_gain.sum() + 1e-9)
    res_gain = bst_res.feature_importance(importance_type="gain")
    res_gain_pct = 100.0 * res_gain / (res_gain.sum() + 1e-9)

    ts = int(tick_df["stat_time_stamp_s"][0])
    print(
        f"\n--- {ts // 60}m ({ts}s) | n={tick_df.height:,} | "
        f"features={len(kept_cols)} (dropped {dropped_n} for nw corr) ---"
    )
    print(
        f"  nw_only : auc={nw_auc:.4f} ll={nw_ll:.4f}\n"
        f"  nw_free : auc={free_auc:.4f} ll={free_ll:.4f} (vs nw: {free_auc - nw_auc:+.4f})\n"
        f"  nw+free : auc={res_auc:.4f} ll={res_ll:.4f} (residual lift: {res_auc - nw_auc:+.4f})"
    )

    summary = (
        pl.DataFrame({
            "feature": kept_cols,
            "nw_spearman": [round(float(corr_row[c] or 0.0), 3) for c in kept_cols],
            "free_gain_pct": [round(float(x), 2) for x in free_gain_pct],
            "free_perm_ll_x1e4": [round(float(x * 1e4), 2) for x in free_perm],
            "resid_gain_pct": [round(float(x), 2) for x in res_gain_pct],
            "resid_perm_ll_x1e4": [round(float(x * 1e4), 2) for x in res_perm],
        })
        .sort("resid_perm_ll_x1e4", descending=True)
        .head(top_k)
    )
    with pl.Config(tbl_rows=top_k, tbl_cols=10, fmt_str_lengths=40):
        print(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean_player_ticks_parquet"))
    parser.add_argument("--max-files", type=int, default=15)
    parser.add_argument("--max-nw-corr", type=float, default=None)
    parser.add_argument("--max-nw-gap-pct", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=15)
    args = parser.parse_args()

    all_files = sorted(str(p) for p in args.data_dir.glob("*.parquet"))
    if not all_files:
        raise FileNotFoundError(f"No parquet files found in {args.data_dir}")
    if args.max_files:
        all_files = all_files[: args.max_files]

    t0 = time.perf_counter()
    print(f"[00:00.0] Scanning {len(all_files)} files for {len(CANDIDATE_COLS)} stats...")
    panel, feature_cols = build_discovery_panel(all_files, ANCHOR_TIMESTAMPS, args.max_nw_gap_pct)
    print(f"[{fmt_elapsed(time.perf_counter() - t0)}] Ready: {panel.height:,} ticks across {len(feature_cols)} features")

    for ts in ANCHOR_TIMESTAMPS:
        tick_df = panel.filter(pl.col("stat_time_stamp_s") == ts)
        if tick_df.height < 1000:
            continue
        screen_timestamp(tick_df, feature_cols, args.max_nw_corr, args.top_k)

    print(f"\nDone in {fmt_elapsed(time.perf_counter() - t0)}")


if __name__ == "__main__":
    main()