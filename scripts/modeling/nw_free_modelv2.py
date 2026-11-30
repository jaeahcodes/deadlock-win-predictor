import argparse
from pathlib import Path
import time
import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

# parquet column to short name summed per team as team_<name>
RAW_STAT_MAP = {
    "player_net_worth": "nw",
    "player_deaths": "deaths",
    "player_damage": "player_dmg",
    "boss_damage": "boss_dmg",
    "player_healing": "player_heal",  # todo verify against self_healing
    "teammate_healing": "mate_heal",
    "player_damage_taken": "dmg_taken",
    "damage_mitigated": "mitigated",
    "shots_hit": "shots_hit",
    "shots_missed": "shots_missed",
    "hero_bullets_hit": "hero_hits",
    "hero_bullets_hit_crit": "hero_crits",
}

# team column to team0 minus team1 diff
DIFF_FEATURE_MAP = {
    "team_nw": "nw_diff",
    "team_deaths": "deaths_diff",
    "boss_dmg_share": "boss_dmg_share_diff",
    "boss_dmg_per_min": "boss_dmg_per_min_diff",
    "shot_accuracy": "shot_accuracy_diff",
    "hero_bullet_share": "hero_bullet_share_diff",
    "crit_rate": "crit_rate_diff",
    "heal_to_dmg_taken": "heal_to_dmg_taken_diff",
    "mitigation_share": "mitigation_share_diff",
}

# model feature sets
BASELINE_COLS = ["nw_diff"]
NW_FREE_COLS = [
    "deaths_diff",
    "boss_dmg_share_diff",
    "boss_dmg_per_min_diff",
    "shot_accuracy_diff",
    "hero_bullet_share_diff",
    "crit_rate_diff",
    "heal_to_dmg_taken_diff",
    "mitigation_share_diff",
]

META_COLS = ["match_id", "team", "player_slot", "stat_time_stamp_s", "winning_team"]


# per team rate features
def add_team_features(team_tick_totals: pl.DataFrame) -> pl.DataFrame:
    elapsed_min = pl.col("stat_time_stamp_s").cast(pl.Float64) / 60.0 + 0.5
    total_heal = pl.col("team_player_heal") + pl.col("team_mate_heal")
    total_shots = pl.col("team_shots_hit") + pl.col("team_shots_missed")
    total_incoming_dmg = pl.col("team_dmg_taken") + pl.col("team_mitigated")

    return team_tick_totals.with_columns([
        # objective pressure
        (pl.col("team_boss_dmg") / (pl.col("team_player_dmg") + pl.col("team_boss_dmg") + 1.0))
            .alias("boss_dmg_share"),
        (pl.col("team_boss_dmg") / elapsed_min)
            .alias("boss_dmg_per_min"),

        # gunplay
        (pl.col("team_shots_hit") / (total_shots + 1.0))
            .alias("shot_accuracy"),
        (pl.col("team_hero_hits") / (pl.col("team_shots_hit") + 1.0))
            .alias("hero_bullet_share"),
        (pl.col("team_hero_crits") / (pl.col("team_hero_hits") + 1.0))
            .alias("crit_rate"),

        # sustain and survivability
        (total_heal / (pl.col("team_dmg_taken") + 1.0))
            .alias("heal_to_dmg_taken"),
        (pl.col("team_mitigated") / (total_incoming_dmg + 1.0))
            .alias("mitigation_share"),
    ])


def fmt_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, rem = divmod(seconds, 60)
    return f"{int(mins)}m {rem:.1f}s"


def load_team_tick_totals(files: list[str]) -> pl.DataFrame:
    player_dedup_aggs = [
        pl.col("winning_team").first().alias("winning_team"),
        *[
            pl.col(raw_col).max().fill_null(0).alias(short_name)
            for raw_col, short_name in RAW_STAT_MAP.items()
        ],
    ]
    team_sum_aggs = [
        pl.len().alias("n_players"),
        pl.col("winning_team").first().alias("winning_team"),
        *[
            pl.col(short_name).sum().alias(f"team_{short_name}")
            for short_name in RAW_STAT_MAP.values()
        ],
    ]

    return (
        pl.scan_parquet(files)
        .select(META_COLS + list(RAW_STAT_MAP.keys()))
        .filter(
            pl.col("match_id").is_not_null()
            & pl.col("team").is_in(["Team0", "Team1"])
            & pl.col("winning_team").is_in(["Team0", "Team1"])
            & pl.col("stat_time_stamp_s").is_not_null()
        )
        # dedup overlapping base and delta player ticks
        .group_by(["match_id", "team", "player_slot", "stat_time_stamp_s"])
        .agg(player_dedup_aggs)
        # sum 6 players into team ticks
        .group_by(["match_id", "stat_time_stamp_s", "team"])
        .agg(team_sum_aggs)
        .collect(engine="streaming")
    )


def pivot_and_diff_teams(team_tick_features: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    # trim columns before joining to save ram
    join_base_cols = list(DIFF_FEATURE_MAP.keys())
    slim = team_tick_features.select(
        ["match_id", "stat_time_stamp_s", "team", "winning_team", "n_players"] + join_base_cols
    )

    team0_df = slim.filter(pl.col("team") == "Team0").drop("team")
    team1_df = slim.filter(pl.col("team") == "Team1").drop(["team", "winning_team"])

    team0_rename = {
        c: f"t0_{c}"
        for c in team0_df.columns
        if c not in {"match_id", "stat_time_stamp_s", "winning_team"}
    }
    team1_rename = {
        c: f"t1_{c}"
        for c in team1_df.columns
        if c not in {"match_id", "stat_time_stamp_s"}
    }

    diff_exprs = [
        (pl.col(f"t0_{base_col}") - pl.col(f"t1_{base_col}"))
        .cast(pl.Float32)
        .alias(diff_col)
        for base_col, diff_col in DIFF_FEATURE_MAP.items()
    ]

    match_tick_diffs = (
        team0_df.rename(team0_rename)
        .join(team1_df.rename(team1_rename), on=["match_id", "stat_time_stamp_s"], how="inner")
        .filter((pl.col("t0_n_players") == 6) & (pl.col("t1_n_players") == 6))
        .with_columns(
            pl.col("stat_time_stamp_s").max().over("match_id").alias("match_max_ts")
        )
        # drop t=0 and final tick to avoid end game leakage
        .filter(
            (pl.col("stat_time_stamp_s") > 0)
            & (pl.col("stat_time_stamp_s") < pl.col("match_max_ts"))
        )
        .with_columns([
            (pl.col("winning_team") == "Team0").cast(pl.Int8).alias("team0_won"),
            *diff_exprs,
        ])
    )

    n_matches = match_tick_diffs["match_id"].n_unique()
    keep_cols = list(dict.fromkeys(["stat_time_stamp_s", "team0_won"] + BASELINE_COLS + NW_FREE_COLS))
    return match_tick_diffs.select(keep_cols), n_matches


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=4,
        learning_rate=0.03,
        l2_regularization=1.0,
        random_state=42,
    )


def eval_timestamp(tick_df: pl.DataFrame, feature_cols: list[str], folds: int) -> tuple[float, float]:
    X = tick_df.select(feature_cols).to_numpy()
    y = tick_df["team0_won"].to_numpy()

    if folds == 1:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
        model = make_model()
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, probs)), float(log_loss(y_val, probs))

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    aucs, losses = [], []
    for train_idx, val_idx in cv.split(X, y):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[val_idx])[:, 1]
        aucs.append(roc_auc_score(y[val_idx], probs))
        losses.append(log_loss(y[val_idx], probs))
    return float(np.mean(aucs)), float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/clean_player_ticks_parquet"),
        help="Directory containing cleaned player-tick Parquet files",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Limit Parquet files for a quick test")
    parser.add_argument("--folds", type=int, default=5, help="CV folds (use 1 for fast 80/20 holdout)")
    parser.add_argument("--min-matches", type=int, default=5000, help="Skip tail timestamps with fewer matches")
    args = parser.parse_args()

    all_files = sorted(str(p) for p in args.data_dir.glob("*.parquet"))
    if not all_files:
        raise FileNotFoundError(f"No parquet files found in {args.data_dir}")
    if args.max_files:
        all_files = all_files[: args.max_files]

    t_start = time.perf_counter()
    print(f"[00:00.0] Scanning {len(all_files)} parquet files from {args.data_dir}...")

    team_tick_totals = load_team_tick_totals(all_files)
    team_tick_features = add_team_features(team_tick_totals)
    match_tick_diffs, n_matches = pivot_and_diff_teams(team_tick_features)

    print(
        f"[{fmt_elapsed(time.perf_counter() - t_start)}] Panel ready: "
        f"{match_tick_diffs.height:,} non-final 6v6 ticks across {n_matches:,} matches"
    )

    timestamps = (
        match_tick_diffs.group_by("stat_time_stamp_s")
        .len()
        .filter(pl.col("len") >= args.min_matches)
        .sort("stat_time_stamp_s")["stat_time_stamp_s"]
        .to_list()
    )
    print(f"Evaluating {len(timestamps)} intervals (>= {args.min_matches:,} matches, folds={args.folds})...\n")

    results = []
    for ts in timestamps:
        interval_start = time.perf_counter()
        tick_df = match_tick_diffs.filter(pl.col("stat_time_stamp_s") == ts)

        nw_auc, nw_logloss = eval_timestamp(tick_df, BASELINE_COLS, args.folds)
        nw_free_auc, nw_free_logloss = eval_timestamp(tick_df, NW_FREE_COLS, args.folds)
        delta_auc = nw_free_auc - nw_auc

        results.append({
            "min": ts // 60,
            "ts_s": ts,
            "matches": tick_df.height,
            "nw_diff_auc": round(nw_auc, 4),
            "nw_free_auc": round(nw_free_auc, 4),
            "nw_free_minus_nw": round(delta_auc, 4),
            "nw_diff_ll": round(nw_logloss, 4),
            "nw_free_ll": round(nw_free_logloss, 4),
        })
        print(
            f"  {ts // 60:2d}m ({ts:4d}s) | n={tick_df.height:9,d} | "
            f"nw={nw_auc:.4f} | nw_free={nw_free_auc:.4f} | delta={delta_auc:+.4f} "
            f"({fmt_elapsed(time.perf_counter() - interval_start)})"
        )

    with pl.Config(tbl_rows=50, tbl_cols=10, fmt_str_lengths=50):
        print("\n=== Per-Interval Performance: nw_diff vs. nw_free (No Final Tick, 6v6 Only) ===")
        print(pl.DataFrame(results))

    print(f"\nDone. Total runtime: {fmt_elapsed(time.perf_counter() - t_start)}")


if __name__ == "__main__":
    main()