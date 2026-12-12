import argparse
import gc
import json
from pathlib import Path
import shutil
import time
import duckdb
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

# base columns standardized per (hero_id, ts_min) on the train split
Z_BASE_COLS = [
    "boss_dmg",
    "neutral_dmg",
    "creep_dmg",
    "player_dmg",
    "dmg_taken",
    "mitigated_per_death",
    "self_heal_per_death",
    "mate_heal",
    "mate_barrier",
    "self_barrier_per_death",
    "denies",
    "boss_dmg_rate",
    "neutral_dmg_rate",
    "creep_dmg_rate",
    "player_dmg_rate",
    "dmg_taken_rate",
    "mitigated_per_death_rate",
    "self_heal_per_death_rate",
    "self_barrier_per_death_rate",
]

# pure single-player allocation and efficiency ratios
SELF_RATIO_COLS = [
    "boss_dmg_mix",
    "player_dmg_mix",
    "creep_dmg_mix",
    "neutral_dmg_mix",
    "d_boss_dmg_mix",
    "d_player_dmg_mix",
    "d_creep_dmg_mix",
    "d_neutral_dmg_mix",
    "dmg_trade_ratio",
    "d_dmg_trade_ratio",
    "sustain_ratio",
    "mitigation_share",
]

# 32 nw_free features: elapsed_min + 19 hero-time z-scores + 12 self ratios
FEATURE_COLS = ["elapsed_min"] + [f"{col}_z" for col in Z_BASE_COLS] + SELF_RATIO_COLS


def format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remaining = divmod(seconds, 60)
    return f"{int(minutes)}m {remaining:.1f}s"


# converts log-odds to probabilities, helper function to lower dependencies
def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


# compares predicted confidence with observed win rate
def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_bins: int = 10,
) -> float:
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, num_bins - 1)
    ece = 0.0
    total_samples = len(y_true)
    for bin_index in range(num_bins):
        mask = bin_ids == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / total_samples) * abs(
            float(y_true[mask].mean()) - float(y_prob[mask].mean())
        )
    return float(ece)


# time-aware platt scaling; every term is odd in margin_diff so zero diff maps to 50%
def make_calibrator_features(
    margin_diff: np.ndarray,
    elapsed_min: np.ndarray,
) -> np.ndarray:
    time_linear = elapsed_min / 30.0
    time_log = np.log1p(elapsed_min) / 3.0
    return np.column_stack([margin_diff, margin_diff * time_linear, margin_diff * time_log])


# preprocess features across raw parquet files
def prepare_feature_cache(
    data_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    duckdb_tmp: Path,
    ticks_per_train_match: int,
    memory_limit: str,
    threads: int,
    max_files: int | None,
    death_smooth: float = 1.0,
) -> None:
    if death_smooth <= 0:
        raise ValueError("death_smooth must be positive")
    death_smooth_val = float(death_smooth)

    files = sorted(data_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    if max_files:
        files = files[:max_files]

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    duckdb_tmp.mkdir(parents=True, exist_ok=True)

    db_path = duckdb_tmp / "feature_prep.duckdb"
    for path in (db_path, Path(f"{db_path}.wal")):
        path.unlink(missing_ok=True)

    file_list_sql = ", ".join(
        f"'{path.as_posix().replace(chr(39), chr(39) * 2)}'" for path in files
    )
    tmp_dir_sql = duckdb_tmp.as_posix().replace("'", "''")

    prep_start_time = time.perf_counter()
    print(f"[0.0s] prepping {len(files)} parquet files in duckdb (death_smooth={death_smooth_val})...")

    conn = duckdb.connect(str(db_path))
    conn.execute(f"SET threads = {threads};")
    conn.execute("SET preserve_insertion_order = false;")
    conn.execute(f"SET memory_limit = '{memory_limit}';")
    conn.execute(f"SET temp_directory = '{tmp_dir_sql}';")

    # 1. dedup, compute per-player flow rates, per-death survivability, and self ratios across every non-final 6v6 tick
    conn.execute(f"""
        CREATE TABLE base_features AS
        WITH dedup AS (
            SELECT
                match_id,
                team,
                player_slot,
                stat_time_stamp_s,
                ANY_VALUE(hero_id) AS hero_id,
                ANY_VALUE(winning_team) AS winning_team,
                MAX(COALESCE(boss_damage, 0))::FLOAT AS boss_dmg,
                MAX(COALESCE(neutral_damage, 0))::FLOAT AS neutral_dmg,
                MAX(COALESCE(creep_damage, 0))::FLOAT AS creep_dmg,
                MAX(COALESCE(player_damage, 0))::FLOAT AS player_dmg,
                MAX(COALESCE(player_damage_taken, 0))::FLOAT AS dmg_taken,
                MAX(COALESCE(player_deaths, 0))::FLOAT AS deaths,
                MAX(COALESCE(damage_mitigated, 0))::FLOAT AS mitigated,
                MAX(COALESCE(self_healing, 0))::FLOAT AS self_heal,
                MAX(COALESCE(teammate_healing, 0))::FLOAT AS mate_heal,
                MAX(COALESCE(teammate_barriering, 0))::FLOAT AS mate_barrier,
                MAX(COALESCE(player_barriering, 0))::FLOAT AS self_barrier,
                MAX(COALESCE(player_denies, 0))::FLOAT AS denies
            FROM read_parquet([{file_list_sql}])
            WHERE match_id IS NOT NULL
              AND hero_id IS NOT NULL
              AND team IN ('Team0', 'Team1')
              AND winning_team IN ('Team0', 'Team1')
              AND stat_time_stamp_s IS NOT NULL
            GROUP BY match_id, team, player_slot, stat_time_stamp_s
        ),
        with_flow AS (
            SELECT
                match_id,
                team,
                player_slot,
                hero_id,
                winning_team,
                stat_time_stamp_s,
                MAX(stat_time_stamp_s) OVER (PARTITION BY match_id) AS match_max_ts,
                GREATEST(
                    60.0::FLOAT,
                    (stat_time_stamp_s - COALESCE(LAG(stat_time_stamp_s) OVER w, 0))::FLOAT
                ) / 60.0::FLOAT AS dt_min,
                boss_dmg, neutral_dmg, creep_dmg, player_dmg, dmg_taken, deaths,
                mitigated, self_heal, mate_heal, mate_barrier, self_barrier, denies,
                GREATEST(0.0::FLOAT, boss_dmg - COALESCE(LAG(boss_dmg) OVER w, 0.0::FLOAT)) AS d_boss_dmg,
                GREATEST(0.0::FLOAT, neutral_dmg - COALESCE(LAG(neutral_dmg) OVER w, 0.0::FLOAT)) AS d_neutral_dmg,
                GREATEST(0.0::FLOAT, creep_dmg - COALESCE(LAG(creep_dmg) OVER w, 0.0::FLOAT)) AS d_creep_dmg,
                GREATEST(0.0::FLOAT, player_dmg - COALESCE(LAG(player_dmg) OVER w, 0.0::FLOAT)) AS d_player_dmg,
                GREATEST(0.0::FLOAT, dmg_taken - COALESCE(LAG(dmg_taken) OVER w, 0.0::FLOAT)) AS d_dmg_taken,
                GREATEST(0.0::FLOAT, deaths - COALESCE(LAG(deaths) OVER w, 0.0::FLOAT)) AS d_deaths,
                GREATEST(0.0::FLOAT, mitigated - COALESCE(LAG(mitigated) OVER w, 0.0::FLOAT)) AS d_mitigated,
                GREATEST(0.0::FLOAT, self_heal - COALESCE(LAG(self_heal) OVER w, 0.0::FLOAT)) AS d_self_heal,
                GREATEST(0.0::FLOAT, self_barrier - COALESCE(LAG(self_barrier) OVER w, 0.0::FLOAT)) AS d_self_barrier
            FROM dedup
            WINDOW w AS (PARTITION BY match_id, team, player_slot ORDER BY stat_time_stamp_s)
        ),
        non_final AS (
            SELECT
                *,
                COUNT(*) OVER (PARTITION BY match_id, stat_time_stamp_s, team) AS team_n,
                COUNT(*) OVER (PARTITION BY match_id, stat_time_stamp_s) AS lobby_n
            FROM with_flow
            WHERE stat_time_stamp_s > 0
        )
        SELECT
            match_id,
            hero_id,
            stat_time_stamp_s,
            CAST(ROUND(stat_time_stamp_s / 60.0) AS INTEGER) AS ts_min,
            (stat_time_stamp_s / 60.0)::FLOAT AS elapsed_min,
            CASE
                WHEN (hash(match_id) % 100) < 80 THEN 0  -- train (80%) hash to avoid leakage
                WHEN (hash(match_id) % 100) < 85 THEN 1  -- early stopping (5%)
                WHEN (hash(match_id) % 100) < 90 THEN 2  -- probability calibration (5%)
                ELSE 3                                   -- untouched test (10%)
            END::TINYINT AS split_id,
            CAST(team = 'Team0' AS TINYINT) AS is_team0,
            CAST(team = winning_team AS TINYINT) AS player_won,
            boss_dmg, neutral_dmg, creep_dmg, player_dmg, dmg_taken,
            (mitigated / (deaths + {death_smooth_val}::FLOAT))::FLOAT AS mitigated_per_death,
            (self_heal / (deaths + {death_smooth_val}::FLOAT))::FLOAT AS self_heal_per_death,
            mate_heal, mate_barrier,
            (self_barrier / (deaths + {death_smooth_val}::FLOAT))::FLOAT AS self_barrier_per_death,
            denies,
            (d_boss_dmg / dt_min)::FLOAT AS boss_dmg_rate,
            (d_neutral_dmg / dt_min)::FLOAT AS neutral_dmg_rate,
            (d_creep_dmg / dt_min)::FLOAT AS creep_dmg_rate,
            (d_player_dmg / dt_min)::FLOAT AS player_dmg_rate,
            (d_dmg_taken / dt_min)::FLOAT AS dmg_taken_rate,
            ((d_mitigated / dt_min) / (d_deaths + {death_smooth_val}::FLOAT))::FLOAT AS mitigated_per_death_rate,
            ((d_self_heal / dt_min) / (d_deaths + {death_smooth_val}::FLOAT))::FLOAT AS self_heal_per_death_rate,
            ((d_self_barrier / dt_min) / (d_deaths + {death_smooth_val}::FLOAT))::FLOAT AS self_barrier_per_death_rate,
            (boss_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0::FLOAT))::FLOAT AS boss_dmg_mix,
            (player_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0::FLOAT))::FLOAT AS player_dmg_mix,
            (creep_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0::FLOAT))::FLOAT AS creep_dmg_mix,
            (neutral_dmg / (player_dmg + boss_dmg + creep_dmg + neutral_dmg + 1.0::FLOAT))::FLOAT AS neutral_dmg_mix,
            (d_boss_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT))::FLOAT AS d_boss_dmg_mix,
            (d_player_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT))::FLOAT AS d_player_dmg_mix,
            (d_creep_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT))::FLOAT AS d_creep_dmg_mix,
            (d_neutral_dmg / (d_player_dmg + d_boss_dmg + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT))::FLOAT AS d_neutral_dmg_mix,
            (player_dmg / ((dmg_taken + 1.0::FLOAT) * (deaths + {death_smooth_val}::FLOAT)))::FLOAT AS dmg_trade_ratio,
            (d_player_dmg / ((d_dmg_taken + 1.0::FLOAT) * (d_deaths + {death_smooth_val}::FLOAT)))::FLOAT AS d_dmg_trade_ratio,
            ((self_heal + mate_heal + mate_barrier + self_barrier) / (dmg_taken + 1.0::FLOAT))::FLOAT AS sustain_ratio,
            (mitigated / (dmg_taken + mitigated + 1.0::FLOAT))::FLOAT AS mitigation_share
        FROM non_final
        WHERE team_n = 6 AND lobby_n = 12;
    """)

    # 2. fit per-(hero_id, ts_min) and per-ts_min stats strictly on split_id = 0 (train)
    mean_aggregations = ", ".join(f"AVG({col})::FLOAT AS {col}__m" for col in Z_BASE_COLS)
    std_aggregations = ", ".join(
        f"GREATEST(COALESCE(STDDEV_SAMP({col}), 1.0), 1e-6)::FLOAT AS {col}__s"
        for col in Z_BASE_COLS
    )

    conn.execute(f"""
        CREATE TABLE hero_zstats AS
        SELECT hero_id, ts_min, COUNT(*)::BIGINT AS n_obs, {mean_aggregations}, {std_aggregations}
        FROM base_features
        WHERE split_id = 0
        GROUP BY hero_id, ts_min;
    """)
    conn.execute(f"""
        CREATE TABLE global_zstats AS
        SELECT ts_min, COUNT(*)::BIGINT AS n_obs, {mean_aggregations}, {std_aggregations}
        FROM base_features
        WHERE split_id = 0
        GROUP BY ts_min;
    """)

    # export lookup tables for live dashboard and downstream inference
    hero_stats_path = (output_dir / "hero_zstats.parquet").as_posix().replace("'", "''")
    global_stats_path = (output_dir / "global_zstats.parquet").as_posix().replace("'", "''")
    conn.execute(f"COPY hero_zstats TO '{hero_stats_path}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    conn.execute(f"COPY global_zstats TO '{global_stats_path}' (FORMAT PARQUET, COMPRESSION ZSTD);")

    # 3. build z-score projection expressions with fallback to global_zstats when hero bucket < 30 rows
    zscore_select_sql = ",\n".join(
        f"""
        LEAST(6.0::FLOAT, GREATEST(-6.0::FLOAT,
            (
                b.{col} - COALESCE(CASE WHEN h.n_obs >= 30 THEN h.{col}__m END, g.{col}__m, 0.0::FLOAT)
            ) / GREATEST(
                COALESCE(CASE WHEN h.n_obs >= 30 THEN h.{col}__s END, g.{col}__s, 1.0::FLOAT),
                1e-6::FLOAT
            )
        ))::FLOAT AS {col}_z
        """
        for col in Z_BASE_COLS
    )
    ratio_select_sql = ", ".join(f"b.{col}" for col in SELF_RATIO_COLS)

    def export_split(split_id: int, filename: str, max_ticks_per_match: int) -> None:
        output_path = (cache_dir / filename).as_posix().replace("'", "''")
        if max_ticks_per_match > 0:
            source_cte = f"""
                WITH chosen_ticks AS (
                    SELECT match_id, stat_time_stamp_s
                    FROM (
                        SELECT
                            match_id,
                            stat_time_stamp_s,
                            ROW_NUMBER() OVER (
                                PARTITION BY match_id
                                ORDER BY hash(match_id, stat_time_stamp_s)
                            ) AS rn
                        FROM (
                            SELECT DISTINCT match_id, stat_time_stamp_s
                            FROM base_features
                            WHERE split_id = {split_id}
                        )
                    )
                    WHERE rn <= {max_ticks_per_match}
                ),
                src AS (
                    SELECT b.*
                    FROM base_features b
                    INNER JOIN chosen_ticks ct
                        ON b.match_id = ct.match_id
                       AND b.stat_time_stamp_s = ct.stat_time_stamp_s
                    WHERE b.split_id = {split_id}
                )
            """
        else:
            source_cte = f"""
                WITH src AS (
                    SELECT * FROM base_features WHERE split_id = {split_id}
                )
            """

        conn.execute(f"""
            COPY (
                {source_cte}
                SELECT
                    b.match_id,
                    b.stat_time_stamp_s,
                    b.is_team0,
                    b.player_won,
                    b.elapsed_min,
                    {zscore_select_sql},
                    {ratio_select_sql}
                FROM src b
                LEFT JOIN hero_zstats h
                    ON b.hero_id = h.hero_id AND b.ts_min = h.ts_min
                LEFT JOIN global_zstats g
                    ON b.ts_min = g.ts_min
            ) TO '{output_path}' (FORMAT PARQUET, COMPRESSION ZSTD, COMPRESSION_LEVEL 3);
        """)

    # train and early-stop use equal ticks per match to avoid long-game overweighting
    # calibration and test keep all granular ticks
    export_split(0, "train.parquet", ticks_per_train_match)
    export_split(1, "early_stop.parquet", ticks_per_train_match)
    export_split(2, "calibration.parquet", 0)
    export_split(3, "test.parquet", 0)

    conn.close()
    for path in (db_path, Path(f"{db_path}.wal")):
        path.unlink(missing_ok=True)
    print(f"[{format_elapsed(time.perf_counter() - prep_start_time)}] feature cache ready in {cache_dir}")


def score_parquet_in_batches(
    model: lgb.Booster,
    parquet_path: Path,
    batch_rows: int = 500_000,
) -> pl.DataFrame:
    split_df = pl.read_parquet(parquet_path)
    margin_chunks = []
    for chunk in split_df.iter_slices(n_rows=batch_rows):
        features_chunk = chunk.select(FEATURE_COLS).to_numpy()
        margin_chunks.append(model.predict(features_chunk, raw_score=True).astype(np.float32))
    margins = np.concatenate(margin_chunks) if margin_chunks else np.empty(0, dtype=np.float32)

    scored_players = split_df.select(
        ["match_id", "stat_time_stamp_s", "elapsed_min", "is_team0", "player_won"]
    ).with_columns(pl.Series("margin", margins))
    del split_df, margin_chunks
    gc.collect()
    return scored_players


def rollup_to_matches(player_scores: pl.DataFrame) -> pl.DataFrame:
    return (
        player_scores.group_by(["match_id", "stat_time_stamp_s"])
        .agg([
            pl.col("elapsed_min").first().alias("elapsed_min"),
            pl.col("margin").filter(pl.col("is_team0") == 1).mean().alias("team0_mean_margin"),
            pl.col("margin").filter(pl.col("is_team0") == 0).mean().alias("team1_mean_margin"),
            pl.col("player_won").filter(pl.col("is_team0") == 1).first().alias("team0_won"),
        ])
        .drop_nulls()
        .with_columns((pl.col("team0_mean_margin") - pl.col("team1_mean_margin")).alias("margin_diff"))
    )


def fit_team_calibrator(calibration_matches: pl.DataFrame) -> dict:
    calibration_features = make_calibrator_features(
        calibration_matches["margin_diff"].to_numpy(),
        calibration_matches["elapsed_min"].to_numpy(),
    )
    calibration_labels = calibration_matches["team0_won"].to_numpy()
    logistic_model = LogisticRegression(fit_intercept=False, C=1e4, max_iter=500)
    logistic_model.fit(calibration_features, calibration_labels)
    weights = [float(value) for value in logistic_model.coef_[0]]
    return {
        "type": "side_agnostic_time_platt",
        "formula": "logit = w0*d + w1*d*(elapsed_min/30) + w2*d*(ln(1+elapsed_min)/3)",
        "weights": {
            "diff": weights[0],
            "diff_x_time_linear": weights[1],
            "diff_x_time_log": weights[2],
        },
        "calibration_match_ticks": int(calibration_matches.height),
    }


def apply_team_calibrator(
    calibrator_config: dict,
    margin_diff: np.ndarray,
    elapsed_min: np.ndarray,
) -> np.ndarray:
    weights = calibrator_config["weights"]
    calibrator_features = make_calibrator_features(margin_diff, elapsed_min)
    logits = (
        calibrator_features[:, 0] * weights["diff"]
        + calibrator_features[:, 1] * weights["diff_x_time_linear"]
        + calibrator_features[:, 2] * weights["diff_x_time_log"]
    )
    return sigmoid(logits)


def evaluate_and_report(
    test_players: pl.DataFrame,
    test_matches: pl.DataFrame,
    calibrator_config: dict,
    output_dir: Path,
    min_test_matches: int,
) -> None:
    player_probs = np.clip(sigmoid(test_players["margin"].to_numpy()), 1e-6, 1.0 - 1e-6)
    player_labels = test_players["player_won"].to_numpy()

    match_probs = np.clip(
        apply_team_calibrator(
            calibrator_config,
            test_matches["margin_diff"].to_numpy(),
            test_matches["elapsed_min"].to_numpy(),
        ),
        1e-6,
        1.0 - 1e-6,
    )
    match_labels = test_matches["team0_won"].to_numpy()
    test_matches = test_matches.with_columns(pl.Series("team0_prob", match_probs))
    test_players = test_players.with_columns(pl.Series("player_prob", player_probs))

    # overall untouched test headline
    favored_probs = np.maximum(match_probs, 1.0 - match_probs)
    lean_accuracy = float(((match_probs >= 0.5) == match_labels).mean())
    print("\nTest Set Summary (10% held-out matches)")
    print(
        f"  player ({test_players.height:,} ticks): "
        f"auc={roc_auc_score(player_labels, player_probs):.4f} | "
        f"logloss={log_loss(player_labels, player_probs):.4f} | "
        f"brier={brier_score_loss(player_labels, player_probs):.4f} | "
        f"ece={expected_calibration_error(player_labels, player_probs):.4f}"
    )
    print(
        f"  match  ({test_matches.height:,} ticks): "
        f"auc={roc_auc_score(match_labels, match_probs):.4f} | "
        f"logloss={log_loss(match_labels, match_probs):.4f} | "
        f"brier={brier_score_loss(match_labels, match_probs):.4f} | "
        f"ece={expected_calibration_error(match_labels, match_probs):.4f} | "
        f"conf={favored_probs.mean() * 100:.1f}% | acc={lean_accuracy * 100:.1f}%"
    )

    # per-timestamp granular confidence and calibration table
    timestamp_counts = (
        test_matches.group_by("stat_time_stamp_s")
        .len()
        .filter(pl.col("len") >= min_test_matches)
        .sort("stat_time_stamp_s")
    )

    stage_rows = []
    for timestamp_s in timestamp_counts["stat_time_stamp_s"].to_list():
        match_slice = test_matches.filter(pl.col("stat_time_stamp_s") == timestamp_s)
        player_slice = test_players.filter(pl.col("stat_time_stamp_s") == timestamp_s)

        stage_match_labels = match_slice["team0_won"].to_numpy()
        stage_match_probs = match_slice["team0_prob"].to_numpy()
        stage_player_labels = player_slice["player_won"].to_numpy()
        stage_player_probs = player_slice["player_prob"].to_numpy()
        if len(np.unique(stage_match_labels)) < 2:
            continue

        stage_favored_probs = np.maximum(stage_match_probs, 1.0 - stage_match_probs)
        stage_lean_correct = (stage_match_probs >= 0.5) == stage_match_labels

        stage_rows.append({
            "min": round(timestamp_s / 60.0, 1),
            "matches": int(match_slice.height),
            "player_auc": round(float(roc_auc_score(stage_player_labels, stage_player_probs)), 4),
            "match_auc": round(float(roc_auc_score(stage_match_labels, stage_match_probs)), 4),
            "logloss": round(float(log_loss(stage_match_labels, stage_match_probs)), 4),
            "brier": round(float(brier_score_loss(stage_match_labels, stage_match_probs)), 4),
            "ece": round(expected_calibration_error(stage_match_labels, stage_match_probs), 4),
            "mean_confidence_pct": round(float(stage_favored_probs.mean()) * 100.0, 1),
            "lean_accuracy_pct": round(float(stage_lean_correct.mean()) * 100.0, 1),
        })

    stage_df = pl.DataFrame(stage_rows)
    stage_df.write_csv(output_dir / "stage_confidence_metrics.csv")
    with pl.Config(tbl_rows=60, tbl_cols=10, tbl_width_chars=140):
        print("\nPer-Timestamp Metrics")
        print(stage_df)

    # reliability table: predicted favored confidence bin vs actual observed win rate
    favored_correct = ((match_probs >= 0.5) == match_labels).astype(np.float64)
    bin_edges = np.arange(0.50, 1.001, 0.05)
    reliability_rows = []
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (favored_probs >= low) & (favored_probs < high if high < 1.0 else favored_probs <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        predicted_pct = float(favored_probs[mask].mean()) * 100.0
        actual_pct = float(favored_correct[mask].mean()) * 100.0
        reliability_rows.append({
            "confidence_bin": f"{int(round(low * 100))}-{int(round(high * 100))}%",
            "match_ticks": count,
            "predicted_pct": round(predicted_pct, 2),
            "actual_win_pct": round(actual_pct, 2),
            "gap_pct": round(actual_pct - predicted_pct, 2),
        })

    reliability_df = pl.DataFrame(reliability_rows)
    reliability_df.write_csv(output_dir / "calibration_reliability.csv")
    with pl.Config(tbl_rows=15, tbl_cols=6, tbl_width_chars=120):
        print("\nCalibration Reliability (favored team win rate)")
        print(reliability_df)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/clean_player_ticks_parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/nw_free_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/nw_free_predictor"))
    parser.add_argument("--duckdb-tmp", type=Path, default=Path("data/duckdb_tmp"))
    parser.add_argument(
        "--ticks-per-train-match",
        type=int,
        default=2,
        help="random ticks sampled per train match (0 keeps all ticks; 2-3 balances phases and ram)",
    )
    parser.add_argument("--max-files", type=int, default=None, help="limit input parquet files for smoke test")
    parser.add_argument("--min-test-matches", type=int, default=200, help="min test matches to print a timestamp")
    parser.add_argument("--memory-limit", type=str, default="6GB")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--num-boost-round", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-data-in-leaf", type=int, default=1000)
    parser.add_argument("--death-smooth", type=float, default=1.0)
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    script_start_time = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    required_files = ["train.parquet", "early_stop.parquet", "calibration.parquet", "test.parquet"]
    missing_cache = any(not (args.cache_dir / filename).exists() for filename in required_files)
    if args.rebuild_cache or missing_cache:  # checks for missing cache files before rebuild
        prepare_feature_cache(
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            output_dir=args.output_dir,
            duckdb_tmp=args.duckdb_tmp,
            ticks_per_train_match=args.ticks_per_train_match,
            memory_limit=args.memory_limit,
            threads=args.threads,
            max_files=args.max_files,
            death_smooth=args.death_smooth,
        )
    else:
        print(f"using existing cache in {args.cache_dir}")

    # load train and early-stopping arrays, build lightgbm datasets, then free raw numpy buffers
    train_start_time = time.perf_counter()
    train_df = pl.read_parquet(args.cache_dir / "train.parquet")
    early_stop_df = pl.read_parquet(args.cache_dir / "early_stop.parquet")
    train_row_count = train_df.height
    train_match_count = train_df["match_id"].n_unique()
    print(
        f"[{format_elapsed(time.perf_counter() - script_start_time)}] training on "
        f"{train_row_count:,} ticks ({train_match_count:,} matches, {len(FEATURE_COLS)} features)..."
    )

    train_features = train_df.select(FEATURE_COLS).to_numpy()
    train_labels = train_df["player_won"].to_numpy()
    del train_df

    early_stop_features = early_stop_df.select(FEATURE_COLS).to_numpy()
    early_stop_labels = early_stop_df["player_won"].to_numpy()
    del early_stop_df
    gc.collect()

    params = {
        "objective": "binary",  # standard for win outcomes
        "metric": "binary_logloss",
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,  # elapsed_min splitting benefits from extra interaction depth
        "min_data_in_leaf": args.min_data_in_leaf,  # large sample allows us to be more demanding of repeatable patterns
        "feature_fraction": 0.8,  # lots of overlap in features so column subsampling limits correlated splits
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "verbose": -1,  # reduces print spam
        "seed": 42,
    }

    # construct early to lower peak ram
    train_dataset = lgb.Dataset(
        train_features,
        label=train_labels,
        feature_name=FEATURE_COLS,
        free_raw_data=True,
    ).construct()
    early_stop_dataset = lgb.Dataset(
        early_stop_features,
        label=early_stop_labels,
        reference=train_dataset,
        free_raw_data=True,
    ).construct()
    del train_features, train_labels, early_stop_features, early_stop_labels
    gc.collect()

    model = lgb.train(
        params,
        train_dataset,
        num_boost_round=args.num_boost_round,  # larger sample improves training
        valid_sets=[early_stop_dataset],
        callbacks=[
            lgb.early_stopping(40, verbose=False),  # early stopping to avoid overfitting
            lgb.log_evaluation(100),
        ],
    )
    del train_dataset, early_stop_dataset
    gc.collect()

    model_path = args.output_dir / "nw_free_player_model.txt"  # for dashboard model carry-over
    model.save_model(str(model_path))
    print(
        f"[{format_elapsed(time.perf_counter() - script_start_time)}] trained in "
        f"{format_elapsed(time.perf_counter() - train_start_time)} "
        f"(best_iter={model.best_iteration}) -> {model_path}"
    )

    # fit side-agnostic time-aware match calibrator on the 5% calibration split
    calibration_players = score_parquet_in_batches(model, args.cache_dir / "calibration.parquet")
    calibration_matches = rollup_to_matches(calibration_players)
    del calibration_players
    gc.collect()

    calibrator_config = fit_team_calibrator(calibration_matches)
    (args.output_dir / "team_calibrator.json").write_text(json.dumps(calibrator_config, indent=2))
    del calibration_matches
    gc.collect()

    # save model metadata for downstream dashboard integration
    metadata = {
        "model_file": "nw_free_player_model.txt",
        "hero_zstats_file": "hero_zstats.parquet",
        "global_zstats_file": "global_zstats.parquet",
        "team_calibrator_file": "team_calibrator.json",
        "feature_cols": FEATURE_COLS,
        "z_base_cols": Z_BASE_COLS,
        "self_ratio_cols": SELF_RATIO_COLS,
        "death_smooth": float(args.death_smooth),
        "best_iteration": int(model.best_iteration),
        "ticks_per_train_match": int(args.ticks_per_train_match),
        "train_row_count": int(train_row_count),
        "train_match_count": int(train_match_count),
        "hyperparams": {
            "learning_rate": float(args.learning_rate),
            "num_leaves": int(args.num_leaves),
            "min_data_in_leaf": int(args.min_data_in_leaf),
            "feature_fraction": float(params["feature_fraction"]),
            "bagging_fraction": float(params["bagging_fraction"]),
            "lambda_l2": float(params["lambda_l2"]),
        },
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # evaluate calibrated confidence across every granular timestamp on untouched 10% test split
    test_players = score_parquet_in_batches(model, args.cache_dir / "test.parquet")
    test_matches = rollup_to_matches(test_players)
    evaluate_and_report(test_players, test_matches, calibrator_config, args.output_dir, args.min_test_matches)

    print(f"\ndone in {format_elapsed(time.perf_counter() - script_start_time)} -> {args.output_dir}")


if __name__ == "__main__":
    main()