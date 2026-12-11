
from pathlib import Path
from typing import Any
import json

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (PROJECT_DIR / "results" / "nw_free_predictor" / "nw_free_predictor_bundle.joblib")

DATA_DIR = PROJECT_DIR / "clean_player_ticks_parquet"


RAW_STAT_ALIASES = {
    "boss_damage": "boss_dmg",
    "neutral_damage": "neutral_dmg",
    "creep_damage": "creep_dmg",
    "player_damage": "player_dmg",
    "player_damage_taken": "dmg_taken",
    "damage_taken": "dmg_taken",
    "player_deaths": "deaths",
    "damage_mitigated": "mitigated",
    "self_healing": "self_heal",
    "teammate_healing": "mate_heal",
    "teammate_barriering": "mate_barrier",
    "player_barriering": "self_barrier",
    "player_denies": "denies",
}

FLOW_STATS = ("boss_dmg", "neutral_dmg", "creep_dmg", "player_dmg", "dmg_taken", "deaths")


def _sigmoid(logits: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def _to_records(rows: Any) -> list[dict[str, Any]]:
    # accepts polars dataframe, pandas dataframe, or list of dicts
    if isinstance(rows, list):
        return rows
    if hasattr(rows, "to_dicts"):
        return rows.to_dicts()
    if hasattr(rows, "to_dict"):
        return rows.to_dict(orient="records")
    raise TypeError("expected a list of dicts, pandas dataframe, or polars dataframe")


def _normalize_table(table: Any) -> dict[str, list[Any]]:
    if isinstance(table, dict):
        return table
    if hasattr(table, "to_dict"):
        try:
            return table.to_dict(as_series=False)
        except TypeError:
            return table.to_dict(orient="list")
    raise TypeError("expected dict, polars dataframe, or pandas dataframe for zstats table")


def _load_parquet_dict(path: Path) -> dict[str, list[Any]]:
    try:
        import polars as pl

        return pl.read_parquet(path).to_dict(as_series=False)
    except ImportError:
        import pandas as pd

        return pd.read_parquet(path).to_dict(orient="list")


def _is_team0(row: dict[str, Any]) -> bool:
    if "is_team0" in row and row["is_team0"] is not None:
        return bool(int(row["is_team0"]))
    team = row.get("team")
    if isinstance(team, str):
        return team.strip().lower() in ("team0", "0", "amber", "amber hand")
    return int(team) == 0


def _get_stat(row: dict[str, Any], short_name: str) -> float:
    if short_name in row and row[short_name] is not None:
        return float(row[short_name])
    for raw_name, alias in RAW_STAT_ALIASES.items():
        if alias == short_name and raw_name in row and row[raw_name] is not None:
            return float(row[raw_name])
    return 0.0


def _get_timestamp_s(row: dict[str, Any]) -> float:
    if "stat_time_stamp_s" in row and row["stat_time_stamp_s"] is not None:
        return float(row["stat_time_stamp_s"])
    if "time_stamp_s" in row and row["time_stamp_s"] is not None:
        return float(row["time_stamp_s"])
    if "elapsed_min" in row and row["elapsed_min"] is not None:
        return float(row["elapsed_min"]) * 60.0
    raise ValueError("each player row must include 'stat_time_stamp_s', 'time_stamp_s', or 'elapsed_min'")


def _player_key(row: dict[str, Any], fallback_idx: int) -> tuple[Any, ...]:
    team_flag = 1 if _is_team0(row) else 0
    if "player_slot" in row and row["player_slot"] is not None:
        return (team_flag, "slot", int(row["player_slot"]))
    if "hero_id" in row and row["hero_id"] is not None:
        return (team_flag, "hero", int(row["hero_id"]))
    return (team_flag, "idx", fallback_idx)


class LiveWinPredictor:
    def __init__(self, bundle_path: str | Path = "results/nw_free_predictor") -> None:
        path = Path(bundle_path)
        if path.is_file() and path.suffix == ".joblib":
            import joblib

            bundle = joblib.load(path)
            self.model: lgb.Booster = (
                lgb.Booster(model_str=bundle["model_str"])
                if "model_str" in bundle
                else bundle["model"]
            )
            self.calibrator: dict[str, Any] = bundle["calibrator"]
            self.metadata: dict[str, Any] = bundle["metadata"]
            hero_table = _normalize_table(bundle["hero_zstats"])
            global_table = _normalize_table(bundle["global_zstats"])
        else:
            self.metadata = json.loads((path / "metadata.json").read_text())
            self.calibrator = json.loads((path / self.metadata["team_calibrator_file"]).read_text())
            self.model = lgb.Booster(model_file=str(path / self.metadata["model_file"]))
            try:
                hero_table = _load_parquet_dict(path / self.metadata["hero_zstats_file"])
                global_table = _load_parquet_dict(path / self.metadata["global_zstats_file"])
            except ImportError:
                import joblib

                fallback_joblib = path / "nw_free_predictor_bundle.joblib"
                if not fallback_joblib.exists():
                    fallback_joblib = path / "nw_free_predictor.joblib"
                bundle = joblib.load(fallback_joblib)
                hero_table = _normalize_table(bundle["hero_zstats"])
                global_table = _normalize_table(bundle["global_zstats"])

        self.feature_cols: list[str] = self.metadata["feature_cols"]
        self.z_base_cols: list[str] = self.metadata["z_base_cols"]
        self.self_ratio_cols: list[str] = self.metadata["self_ratio_cols"]

        self._global_by_min, self._global_mins = self._index_global(global_table)
        self._hero_by_id = self._index_heroes(hero_table)

    def _index_global(
        self, table: dict[str, list[Any]]
    ) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], list[int]]:
        by_min: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        ts_mins = table["ts_min"]
        for i, ts_min in enumerate(ts_mins):
            means = np.array([float(table[f"{c}__m"][i]) for c in self.z_base_cols], dtype=np.float32)
            stds = np.array([float(table[f"{c}__s"][i]) for c in self.z_base_cols], dtype=np.float32)
            by_min[int(ts_min)] = (means, np.maximum(stds, 1e-6))
        return by_min, sorted(by_min.keys())

    def _index_heroes(
        self, table: dict[str, list[Any]]
    ) -> dict[int, tuple[list[int], dict[int, tuple[np.ndarray, np.ndarray]]]]:
        grouped: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
        hero_ids = table["hero_id"]
        ts_mins = table["ts_min"]
        n_obs = table["n_obs"]
        for i in range(len(hero_ids)):
            # matches training rule use hero bucket when n_obs >= 30
            if int(n_obs[i]) < 30:
                continue
            hid = int(hero_ids[i])
            t_min = int(ts_mins[i])
            means = np.array([float(table[f"{c}__m"][i]) for c in self.z_base_cols], dtype=np.float32)
            stds = np.array([float(table[f"{c}__s"][i]) for c in self.z_base_cols], dtype=np.float32)
            grouped.setdefault(hid, {})[t_min] = (means, np.maximum(stds, 1e-6))
        return {hid: (sorted(m.keys()), m) for hid, m in grouped.items()}

    @staticmethod
    def _interpolate_stats(
        target_min: float,
        available_mins: list[int],
        lookup: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        if target_min <= available_mins[0]:
            return lookup[available_mins[0]]
        if target_min >= available_mins[-1]:
            return lookup[available_mins[-1]]

        idx = int(np.searchsorted(available_mins, target_min))
        hi_min = available_mins[idx]
        if hi_min == target_min:
            return lookup[hi_min]
        lo_min = available_mins[idx - 1]
        weight = (target_min - lo_min) / (hi_min - lo_min)
        lo_m, lo_s = lookup[lo_min]
        hi_m, hi_s = lookup[hi_min]
        return lo_m + weight * (hi_m - lo_m), lo_s + weight * (hi_s - lo_s)

    def _lookup_zstats(self, hero_id: int | None, elapsed_min: float) -> tuple[np.ndarray, np.ndarray]:
        # use hero-specific curve when elapsed_min is within hero's >=30
        if hero_id is not None and int(hero_id) in self._hero_by_id:
            hero_mins, hero_lookup = self._hero_by_id[int(hero_id)]
            if hero_mins[0] <= elapsed_min <= hero_mins[-1]:
                return self._interpolate_stats(elapsed_min, hero_mins, hero_lookup)
        if self._global_mins:
            return self._interpolate_stats(elapsed_min, self._global_mins, self._global_by_min)
        return np.zeros(len(self.z_base_cols), dtype=np.float32), np.ones(len(self.z_base_cols), dtype=np.float32)

    def _build_feature_row(
        self,
        row: dict[str, Any],
        prev_row: dict[str, Any] | None,
    ) -> np.ndarray:
        curr_ts = _get_timestamp_s(row)
        elapsed_min = curr_ts / 60.0
        prev_ts = _get_timestamp_s(prev_row) if prev_row is not None else 0.0
        dt_min = max(60.0, curr_ts - prev_ts) / 60.0

        stats = {name: _get_stat(row, name) for name in set(RAW_STAT_ALIASES.values())}
        deltas = {
            name: max(0.0, stats[name] - (_get_stat(prev_row, name) if prev_row is not None else 0.0))
            for name in FLOW_STATS
        }

        # 18 raw/flow stats standardized in metadata["z_base_cols"] order
        z_lookup = {
            "boss_dmg": stats["boss_dmg"],
            "neutral_dmg": stats["neutral_dmg"],
            "creep_dmg": stats["creep_dmg"],
            "player_dmg": stats["player_dmg"],
            "dmg_taken": stats["dmg_taken"],
            "deaths": stats["deaths"],
            "mitigated": stats["mitigated"],
            "self_heal": stats["self_heal"],
            "mate_heal": stats["mate_heal"],
            "mate_barrier": stats["mate_barrier"],
            "self_barrier": stats["self_barrier"],
            "denies": stats["denies"],
            "boss_dmg_rate": deltas["boss_dmg"] / dt_min,
            "neutral_dmg_rate": deltas["neutral_dmg"] / dt_min,
            "creep_dmg_rate": deltas["creep_dmg"] / dt_min,
            "player_dmg_rate": deltas["player_dmg"] / dt_min,
            "dmg_taken_rate": deltas["dmg_taken"] / dt_min,
            "deaths_rate": deltas["deaths"] / dt_min,
        }
        z_raw = np.array([z_lookup[col] for col in self.z_base_cols], dtype=np.float32)

        hero_id = row.get("hero_id")
        means, stds = self._lookup_zstats(int(hero_id) if hero_id is not None else None, elapsed_min)
        z_scores = np.clip((z_raw - means) / stds, -6.0, 6.0)

        # 12 single-player allocation and efficiency ratios in metadata["self_ratio_cols"] order
        total_dmg = stats["player_dmg"] + stats["boss_dmg"] + stats["creep_dmg"] + stats["neutral_dmg"] + 1.0
        d_total_dmg = deltas["player_dmg"] + deltas["boss_dmg"] + deltas["creep_dmg"] + deltas["neutral_dmg"] + 1.0

        ratio_lookup = {
            "boss_dmg_mix": stats["boss_dmg"] / total_dmg,
            "player_dmg_mix": stats["player_dmg"] / total_dmg,
            "creep_dmg_mix": stats["creep_dmg"] / total_dmg,
            "neutral_dmg_mix": stats["neutral_dmg"] / total_dmg,
            "d_boss_dmg_mix": deltas["boss_dmg"] / d_total_dmg,
            "d_player_dmg_mix": deltas["player_dmg"] / d_total_dmg,
            "d_creep_dmg_mix": deltas["creep_dmg"] / d_total_dmg,
            "d_neutral_dmg_mix": deltas["neutral_dmg"] / d_total_dmg,
            "dmg_trade_ratio": (stats["player_dmg"] + stats["boss_dmg"]) / (stats["dmg_taken"] + 1.0),
            "d_dmg_trade_ratio": (deltas["player_dmg"] + deltas["boss_dmg"]) / (deltas["dmg_taken"] + 1.0),
            "sustain_ratio": (
                stats["self_heal"] + stats["mate_heal"] + stats["mate_barrier"] + stats["self_barrier"]
            )
            / (stats["dmg_taken"] + 1.0),
            "mitigation_share": stats["mitigated"] / (stats["dmg_taken"] + stats["mitigated"] + 1.0),
        }
        ratios = np.array([ratio_lookup[col] for col in self.self_ratio_cols], dtype=np.float32)

        return np.concatenate(([np.float32(elapsed_min)], z_scores, ratios))

    def _calibrate(self, margin_diff: float, elapsed_min: float) -> float:
        weights = self.calibrator["weights"]
        time_linear = elapsed_min / 30.0
        time_log = float(np.log1p(elapsed_min)) / 3.0
        logit = margin_diff * (
            weights["diff"]
            + weights["diff_x_time_linear"] * time_linear
            + weights["diff_x_time_log"] * time_log
        )
        return float(_sigmoid(logit))

    def predict_snapshot(
        self,
        players: Any,
        prev_players: Any = None,
        top_n_drivers: int = 5,
    ) -> dict[str, Any]:
        """scores a single 12-player timestamp snapshot.

        if prev_players is omitted match-to-date averages
        """
        curr_rows = _to_records(players)
        if not curr_rows:
            raise ValueError("players input is empty")

        prev_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
        if prev_players is not None:
            for idx, prow in enumerate(_to_records(prev_players)):
                prev_lookup[_player_key(prow, idx)] = prow

        feature_matrix = np.vstack(
            [
                self._build_feature_row(row, prev_lookup.get(_player_key(row, idx)))
                for idx, row in enumerate(curr_rows)
            ]
        )

        contribs = self.model.predict(feature_matrix, pred_contrib=True)
        margins = contribs.sum(axis=1)
        team0_mask = np.array([_is_team0(row) for row in curr_rows], dtype=bool)
        if not team0_mask.any() or team0_mask.all():
            raise ValueError("players input must contain rows from both Team0 and Team1")

        elapsed_min = float(np.mean(feature_matrix[:, 0]))
        t0_margin = float(margins[team0_mask].mean())
        t1_margin = float(margins[~team0_mask].mean())
        margin_diff = t0_margin - t1_margin
        team0_prob = self._calibrate(margin_diff, elapsed_min)

        # match-level feature drivers favoring team0 (+) vs team1 (-), excluding elapsed_min
        team_shap_diff = contribs[team0_mask, :-1].mean(axis=0) - contribs[~team0_mask, :-1].mean(axis=0)
        driver_pairs = [
            (name, float(val))
            for name, val in zip(self.feature_cols, team_shap_diff)
            if name != "elapsed_min"
        ]
        driver_pairs.sort(key=lambda item: abs(item[1]), reverse=True)

        player_outputs = []
        for idx, row in enumerate(curr_rows):
            player_shap = [
                (name, float(val))
                for name, val in zip(self.feature_cols, contribs[idx, :-1])
                if name != "elapsed_min"
            ]
            player_shap.sort(key=lambda item: abs(item[1]), reverse=True)
            player_outputs.append(
                {
                    "team": "Team0" if team0_mask[idx] else "Team1",
                    "hero_id": row.get("hero_id"),
                    "player_slot": row.get("player_slot"),
                    "margin": float(margins[idx]),
                    "player_win_prob": float(_sigmoid(margins[idx])),
                    "top_drivers": player_shap[:top_n_drivers],
                }
            )

        return {
            "elapsed_min": round(elapsed_min, 2),
            "team0_win_prob": team0_prob,
            "team1_win_prob": 1.0 - team0_prob,
            "favored_team": "Team0" if team0_prob >= 0.5 else "Team1",
            "confidence": max(team0_prob, 1.0 - team0_prob),
            "margin_diff": margin_diff,
            "top_drivers": driver_pairs[:top_n_drivers],
            "players": player_outputs,
        }

    def predict_match_timeline(
        self,
        match_rows: Any,
        top_n_drivers: int = 5,
    ) -> list[dict[str, Any]]:
        """scores every timestamp in a single match in chronological order."""
        rows = _to_records(match_rows)
        by_ts: dict[float, list[dict[str, Any]]] = {}
        for row in rows:
            ts = _get_timestamp_s(row)
            if ts > 0:
                by_ts.setdefault(ts, []).append(row)

        timeline = []
        prev_rows = None
        for ts in sorted(by_ts.keys()):
            curr_rows = by_ts[ts]
            team_flags = {_is_team0(r) for r in curr_rows}
            if len(team_flags) == 2:
                prediction = self.predict_snapshot(curr_rows, prev_players=prev_rows, top_n_drivers=top_n_drivers)
                prediction["stat_time_stamp_s"] = ts
                timeline.append(prediction)
            prev_rows = curr_rows
        return timeline

@st.cache_resource
def load_live_predictor():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {MODEL_PATH}"
        )

    return LiveWinPredictor(MODEL_PATH)

def prepare_selected_match(conn, file_list_sql, match_id):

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
                MAX(COALESCE(shots_hit, 0))::FLOAT AS shots_hit,
                MAX(COALESCE(shots_missed, 0))::FLOAT AS shots_missed,
                MAX(COALESCE(hero_bullets_hit, 0))::FLOAT AS hero_hits,
                MAX(COALESCE(hero_bullets_hit_crit, 0))::FLOAT AS hero_crits,
                MAX(COALESCE(damage_mitigated, 0))::FLOAT AS mitigated,
                MAX(COALESCE(self_healing, 0))::FLOAT AS self_heal,
                MAX(COALESCE(teammate_healing, 0))::FLOAT AS mate_heal,
                MAX(COALESCE(teammate_barriering, 0))::FLOAT AS mate_barrier,
                MAX(COALESCE(player_barriering, 0))::FLOAT AS self_barrier,
                MAX(COALESCE(player_denies, 0))::FLOAT AS denies
            FROM read_parquet([{file_list_sql}])
            WHERE match_id = {match_id}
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
                MAX(stat_time_stamp_s) OVER (
                    PARTITION BY match_id
                ) AS match_max_ts,
                GREATEST(
                    60.0::FLOAT,
                    (
                        stat_time_stamp_s
                        - COALESCE(LAG(stat_time_stamp_s) OVER w, 0)
                    )::FLOAT
                ) / 60.0::FLOAT AS dt_min,
                boss_dmg, neutral_dmg, creep_dmg, player_dmg,
                dmg_taken, deaths, shots_hit, shots_missed,
                hero_hits, hero_crits, mitigated, self_heal,
                mate_heal, mate_barrier, self_barrier, denies,
                GREATEST(
                    0.0::FLOAT,
                    boss_dmg - COALESCE(
                        LAG(boss_dmg) OVER w, 0.0::FLOAT
                    )
                ) AS d_boss_dmg,
                GREATEST(
                    0.0::FLOAT,
                    neutral_dmg - COALESCE(
                        LAG(neutral_dmg) OVER w, 0.0::FLOAT
                    )
                ) AS d_neutral_dmg,
                GREATEST(
                    0.0::FLOAT,
                    creep_dmg - COALESCE(
                        LAG(creep_dmg) OVER w, 0.0::FLOAT
                    )
                ) AS d_creep_dmg,
                GREATEST(
                    0.0::FLOAT,
                    player_dmg - COALESCE(
                        LAG(player_dmg) OVER w, 0.0::FLOAT
                    )
                ) AS d_player_dmg,
                GREATEST(
                    0.0::FLOAT,
                    dmg_taken - COALESCE(
                        LAG(dmg_taken) OVER w, 0.0::FLOAT
                    )
                ) AS d_dmg_taken,
                GREATEST(
                    0.0::FLOAT,
                    deaths - COALESCE(
                        LAG(deaths) OVER w, 0.0::FLOAT
                    )
                ) AS d_deaths
            FROM dedup
            WINDOW w AS (
                PARTITION BY match_id, team, player_slot
                ORDER BY stat_time_stamp_s
            )
        ),
        non_final AS (
            SELECT
                *,
                COUNT(*) OVER (
                    PARTITION BY match_id, stat_time_stamp_s, team
                ) AS team_n,
                COUNT(*) OVER (
                    PARTITION BY match_id, stat_time_stamp_s
                ) AS lobby_n
            FROM with_flow
            WHERE stat_time_stamp_s > 0
                AND stat_time_stamp_s < match_max_ts
        )
        SELECT
            match_id,
            team,
            player_slot,
            hero_id,
            winning_team,
            stat_time_stamp_s,
            CAST(ROUND(stat_time_stamp_s / 60.0) AS INTEGER) AS ts_min,
            (stat_time_stamp_s / 60.0)::FLOAT AS elapsed_min,
            CAST(team = 'Team0' AS TINYINT) AS is_team0,
            CAST(team = winning_team AS TINYINT) AS player_won,
            boss_dmg, neutral_dmg, creep_dmg, player_dmg,
            dmg_taken, deaths, mitigated, self_heal,
            mate_heal, mate_barrier, self_barrier, denies,
            (d_boss_dmg / dt_min)::FLOAT AS boss_dmg_rate,
            (d_neutral_dmg / dt_min)::FLOAT AS neutral_dmg_rate,
            (d_creep_dmg / dt_min)::FLOAT AS creep_dmg_rate,
            (d_player_dmg / dt_min)::FLOAT AS player_dmg_rate,
            (d_dmg_taken / dt_min)::FLOAT AS dmg_taken_rate,
            (d_deaths / dt_min)::FLOAT AS deaths_rate,
            (
                boss_dmg
                / (
                    player_dmg + boss_dmg
                    + creep_dmg + neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS boss_dmg_mix,
            (
                player_dmg
                / (
                    player_dmg + boss_dmg
                    + creep_dmg + neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS player_dmg_mix,
            (
                creep_dmg
                / (
                    player_dmg + boss_dmg
                    + creep_dmg + neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS creep_dmg_mix,
            (
                neutral_dmg
                / (
                    player_dmg + boss_dmg
                    + creep_dmg + neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS neutral_dmg_mix,
            (
                d_boss_dmg
                / (
                    d_player_dmg + d_boss_dmg
                    + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS d_boss_dmg_mix,
            (
                d_player_dmg
                / (
                    d_player_dmg + d_boss_dmg
                    + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS d_player_dmg_mix,
            (
                d_creep_dmg
                / (
                    d_player_dmg + d_boss_dmg
                    + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS d_creep_dmg_mix,
            (
                d_neutral_dmg
                / (
                    d_player_dmg + d_boss_dmg
                    + d_creep_dmg + d_neutral_dmg + 1.0::FLOAT
                )
            )::FLOAT AS d_neutral_dmg_mix,
            (
                shots_hit / (shots_hit + shots_missed + 1.0::FLOAT)
            )::FLOAT AS shot_accuracy,
            (
                hero_hits / (shots_hit + 1.0::FLOAT)
            )::FLOAT AS hero_bullet_share,
            (
                hero_crits / (hero_hits + 1.0::FLOAT)
            )::FLOAT AS crit_rate,
            (
                (player_dmg + boss_dmg) / (dmg_taken + 1.0::FLOAT)
            )::FLOAT AS dmg_trade_ratio,
            (
                (d_player_dmg + d_boss_dmg) / (d_dmg_taken + 1.0::FLOAT)
            )::FLOAT AS d_dmg_trade_ratio,
            (
                (
                    self_heal + mate_heal
                    + mate_barrier + self_barrier
                ) / (dmg_taken + 1.0::FLOAT)
            )::FLOAT AS sustain_ratio,
            (
                mitigated / (dmg_taken + mitigated + 1.0::FLOAT)
            )::FLOAT AS mitigation_share
        FROM non_final
        WHERE team_n = 6 AND lobby_n = 12;
    """)

    result = conn.execute(
        "SELECT * FROM base_features"
    ).fetchdf()

    return pl.from_pandas(result)

def predictSelectedMatch(match_id, player_team, player_hero):

    if player_team in (0, "0"):
        player_team = "Team0"
    elif player_team in (1, "1"):
        player_team = "Team1"

    if player_team not in ("Team0", "Team1"):
        raise ValueError(f"Invalid player_team: {player_team}")

    parquet_files = sorted(DATA_DIR.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(f"No Parquet files found in {DATA_DIR}")

    file_list_sql = ", ".join(
        "'" + str(path).replace("'", "''") + "'"
        for path in parquet_files
    )

    conn = duckdb.connect()

    try:
        base_features = prepare_selected_match(
            conn,
            file_list_sql,
            match_id,
        )
    finally:
        conn.close()

    if base_features.is_empty():
        return pl.DataFrame()

    predictor = load_live_predictor()

    timeline = predictor.predict_match_timeline(base_features)

    if not timeline:
        return pl.DataFrame()

    match_metadata = (
        base_features
        .select(
            pl.col("match_id").first(),
            pl.col("winning_team").first(),
        )
        .row(0, named=True)
    )

    results = []

    for prediction in timeline:

        # find the selected player's individual prediction
        selected_player = next(
            (
                player
                for player in prediction["players"]
                if player["team"] == player_team
                and player["hero_id"] == player_hero
            ),
            None
        )

        if selected_player is None:
            continue

        team0_prob = prediction["team0_win_prob"]

        player_prob = (
            team0_prob
            if player_team == "Team0"
            else 1.0 - team0_prob
        )

        results.append({
            "match_id": match_metadata["match_id"],
            "stat_time_stamp_s": prediction["stat_time_stamp_s"],
            "winning_team": match_metadata["winning_team"],
            "elapsed_min": prediction["elapsed_min"],

            "team0_win_prob": prediction["team0_win_prob"],
            "team1_win_prob": prediction["team1_win_prob"],
            "player_team": player_team,
            "player_win_prob": player_prob,

            # selected player's individual model results
            "hero_id": selected_player["hero_id"],
            "player_slot": selected_player["player_slot"],
            "player_margin": selected_player["margin"],
            "individual_player_prob": selected_player["player_win_prob"],
            "player_top_drivers": json.dumps([
            {
                "feature": feature,
                "contribution": float(contribution)
            }
            for feature, contribution in selected_player["top_drivers"]
        ]),

            # match-level results
            "margin_diff": prediction["margin_diff"],
            "favored_team": prediction["favored_team"],
            "confidence": prediction["confidence"],
        })

    return pl.DataFrame(results, strict=False)
