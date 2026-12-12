import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from predictor import LiveWinPredictor
except ImportError:
    from dashboard.predictor import LiveWinPredictor

from modules.matchsearch import norm_team

PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "results" / "nw_free_predictor"

STAT_CANDIDATES = {
    "boss_damage": ("boss_damage",),
    "neutral_damage": ("neutral_damage",),
    "creep_damage": ("creep_damage",),
    "player_damage": ("player_damage",),
    "player_damage_taken": ("player_damage_taken", "damage_taken"),
    "player_deaths": ("deaths", "player_deaths"),
    "damage_mitigated": ("damage_mitigated",),
    "self_healing": ("self_healing",),
    "teammate_healing": ("teammate_healing",),
    "teammate_barriering": ("teammate_barriering",),
    "player_barriering": ("player_barriering",),
    "player_denies": ("denies", "player_denies"),
}

FEATURE_LABELS = {
    "boss_dmg_z": "Total objective damage",
    "neutral_dmg_z": "Total jungle farming",
    "creep_dmg_z": "Lane wave clear",
    "player_dmg_z": "Hero damage output",
    "dmg_taken_z": "Damage taken / positioning",
    "mitigated_per_death_z": "Damage mitigated per death",
    "self_heal_per_death_z": "Self-healing per death",
    "mate_heal_z": "Teammate healing",
    "mate_barrier_z": "Teammate shielding",
    "self_barrier_per_death_z": "Self-shielding per death",
    "denies_z": "Soul denies",
    "boss_dmg_rate_z": "Recent objective pace",
    "neutral_dmg_rate_z": "Recent jungle pace",
    "creep_dmg_rate_z": "Recent wave-clear pace",
    "player_dmg_rate_z": "Recent hero damage pace",
    "dmg_taken_rate_z": "Recent damage taken",
    "mitigated_per_death_rate_z": "Recent mitigation per death",
    "self_heal_per_death_rate_z": "Recent self-healing per death",
    "self_barrier_per_death_rate_z": "Recent self-shielding per death",
    "boss_dmg_mix": "Objective damage share",
    "player_dmg_mix": "Hero-fighting damage share",
    "creep_dmg_mix": "Wave-clear damage share",
    "neutral_dmg_mix": "Jungle damage share",
    "d_boss_dmg_mix": "Recent objective-push share",
    "d_player_dmg_mix": "Recent hero-fighting share",
    "d_creep_dmg_mix": "Recent lane-push share",
    "d_neutral_dmg_mix": "Recent jungle share",
    "dmg_trade_ratio": "Death-adjusted damage trading",
    "d_dmg_trade_ratio": "Recent death-adjusted trading",
    "sustain_ratio": "Healing & barrier sustain",
    "mitigation_share": "Damage mitigation share",
}


@st.cache_resource
def load_live_predictor() -> LiveWinPredictor:
    if not (MODEL_DIR / "metadata.json").exists():
        raise FileNotFoundError(f"Dec 11 model directory not found: {MODEL_DIR}")
    return LiveWinPredictor(MODEL_DIR)


def unpack_match_ticks(match_info: dict[str, Any], end_buffer_s: int = 90) -> list[dict[str, Any]]:
    players = match_info.get("players") or []
    all_ts = [
        int(s["time_stamp_s"])
        for p in players
        for s in (p.get("stats") or [])
        if s.get("time_stamp_s") is not None
    ]
    if not all_ts:
        return []

    max_ts = max(all_ts)
    dur_s = int(match_info.get("duration_s") or 0)
    cutoff = min(max_ts, dur_s - end_buffer_s) if dur_s >= 360 else max_ts

    def _collect(limit_ts: int) -> list[dict[str, Any]]:
        rows = []
        for p in players:
            team = norm_team(p.get("team"))
            if team is None:
                continue
            for s in p.get("stats") or []:
                ts_raw = s.get("time_stamp_s")
                if ts_raw is None:
                    continue
                ts_int = int(ts_raw)
                if ts_int <= 0 or ts_int >= limit_ts:
                    continue
                row: dict[str, Any] = {
                    "team": team,
                    "player_slot": int(p.get("player_slot", 0)),
                    "hero_id": int(p.get("hero_id", 0)),
                    "stat_time_stamp_s": ts_int,
                }
                for dst, cands in STAT_CANDIDATES.items():
                    val = 0.0
                    for c in cands:
                        if c in s and s[c] is not None:
                            val = float(s[c])
                            break
                    row[dst] = val
                rows.append(row)
        return rows

    ticks = _collect(cutoff)
    return ticks if ticks else _collect(max_ts)


def predict_match_from_metadata(
    match_info: dict[str, Any],
    player_team: Any,
    player_hero: int,
    top_n_drivers: int = 10,
) -> pd.DataFrame:
    team_norm = norm_team(player_team)
    if team_norm not in ("Team0", "Team1"):
        raise ValueError(f"Invalid player_team: {player_team}")

    ticks = unpack_match_ticks(match_info)
    if not ticks:
        return pd.DataFrame()

    predictor = load_live_predictor()
    timeline = predictor.predict_match_timeline(ticks, top_n_drivers=top_n_drivers)
    if not timeline:
        return pd.DataFrame()

    match_id = int(match_info.get("match_id", 0))
    winning_team = norm_team(match_info.get("winning_team")) or "Unknown"

    results = []
    for prediction in timeline:
        selected_player = next(
            (
                p
                for p in prediction["players"]
                if p["team"] == team_norm and int(p["hero_id"]) == int(player_hero)
            ),
            None,
        )
        if selected_player is None:
            continue

        team0_prob = prediction["team0_win_prob"]
        player_prob = team0_prob if team_norm == "Team0" else 1.0 - team0_prob
        ts = prediction.get("stat_time_stamp_s", prediction["elapsed_min"] * 60.0)

        results.append(
            {
                "match_id": match_id,
                "stat_time_stamp_s": float(ts),
                "winning_team": winning_team,
                "elapsed_min": prediction["elapsed_min"],
                "team0_win_prob": team0_prob,
                "team1_win_prob": prediction["team1_win_prob"],
                "player_team": team_norm,
                "player_win_prob": player_prob,
                "hero_id": selected_player["hero_id"],
                "player_slot": selected_player["player_slot"],
                "player_margin": selected_player["margin"],
                "individual_player_prob": selected_player["player_win_prob"],
                "player_top_drivers": json.dumps(
                    [
                        {
                            "feature": FEATURE_LABELS.get(feat, feat),
                            "contribution": float(val),
                        }
                        for feat, val in selected_player["top_drivers"]
                    ]
                ),
                "margin_diff": prediction["margin_diff"],
                "favored_team": prediction["favored_team"],
                "confidence": prediction["confidence"],
            }
        )

    return pd.DataFrame(results)
