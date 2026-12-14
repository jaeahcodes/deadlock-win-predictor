import random
import time
from typing import Any

import certifi
import pandas as pd
import requests
import streamlit as st

DEADLOCK_HEROES = {
    1: "Infernus", 2: "Seven", 3: "Vindicta", 4: "Lady Geist", 6: "Abrams",
    7: "Wraith", 8: "McGinnis", 10: "Paradox", 11: "Dynamo", 12: "Kelvin",
    13: "Haze", 14: "Holliday", 15: "Bebop", 16: "Calico", 17: "Grey Talon",
    18: "Mo & Krill", 19: "Shiv", 20: "Ivy", 25: "Warden", 27: "Yamato",
    31: "Lash", 35: "Viscous", 50: "Pocket", 52: "Mirage", 58: "Vyper",
    60: "Sinclair", 63: "Mina", 64: "Drifter", 65: "Venator", 66: "Victor",
    67: "Paige", 69: "The Doorman", 72: "Billy", 76: "Graves", 77: "Apollo",
    78: "Deadman Danny", 79: "Rem", 80: "Silver", 81: "Celeste", 84: "Rat King",
    85: "Solomon", 86: "Violet", 87: "Nurse Harrow", 88: "Baba",
}

UNRELEASED_HEROES = {
    21: "Kali", 32: "Duo", 34: "Akimbo", 36: "Ballista", 38: "Gunslinger",
    39: "The Boss", 46: "Generic Person", 53: "Fathom", 54: "Cadence",
    56: "Bomber", 68: "Boho", 73: "Druid", 74: "Graf", 75: "Fortuna",
}

ALL_HEROES = {**DEADLOCK_HEROES, **UNRELEASED_HEROES}
API_BASE = "https://api.deadlock-api.com/v1"
HEADERS = {"User-Agent": "deadlock-win-predictor-dashboard/1.0"}


def norm_team(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("0", "team0", "k_ecitadellobbyteam_team0"):
        return "Team0"
    if s in ("1", "team1", "k_ecitadellobbyteam_team1"):
        return "Team1"
    return None


def _get_json(url: str, timeout: int = 20, retries: int = 3) -> Any:
    for attempt in range(retries):
        resp = requests.get(url, headers=HEADERS, timeout=timeout, verify=certifi.where())
        if resp.status_code == 404:
            return None
        if resp.status_code in (429, 502, 503, 504) and attempt < retries - 1:
            time.sleep(1.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_match_metadata(match_id: int) -> dict[str, Any] | None:
    data = _get_json(f"{API_BASE}/matches/{int(match_id)}/metadata")
    if not isinstance(data, dict):
        return None
    return data.get("match_info", data)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_recent_match_ids() -> list[int]:
    data = _get_json(f"{API_BASE}/matches/recently-fetched")
    if not isinstance(data, list):
        return []
    ids: list[int] = []
    for item in data:
        if isinstance(item, dict) and item.get("match_id") is not None:
            dur = item.get("duration_s")
            if dur is None or int(dur) >= 360:
                ids.append(int(item["match_id"]))
        elif isinstance(item, int):
            ids.append(item)
    return ids


def pick_random_match_id() -> int | None:
    ids = fetch_recent_match_ids()
    return random.choice(ids) if ids else None


def get_match_roster(match_info: dict[str, Any]) -> pd.DataFrame:
    match_id = int(match_info.get("match_id", 0))
    win_team = norm_team(match_info.get("winning_team"))
    dur_min = float(match_info.get("duration_s") or 0) / 60.0

    rows = []
    for p in match_info.get("players") or []:
        team = norm_team(p.get("team"))
        hero_id = int(p.get("hero_id", 0))
        if team is None:
            continue
        rows.append(
            {
                "match_id": match_id,
                "hero_id": hero_id,
                "hero": ALL_HEROES.get(hero_id, f"Hero {hero_id}"),
                "team": team,
                "winning_team": win_team or "Unknown",
                "outcome": "Won" if (win_team and team == win_team) else "Lost",
                "duration_minutes": round(dur_min, 1),
                "player_slot": int(p.get("player_slot", 0)),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["team", "hero"]).reset_index(drop=True)


def _extract_gold_breakdown(stat: dict[str, Any]) -> dict[str, float]:
    out = {
        "gold_players": float(stat.get("gold_player") or 0) + float(stat.get("gold_player_orbs") or 0) +
        float(stat.get("gold_source_assists_gold") or 0) + float(stat.get("gold_source_ability_assassinate_gold") or 0),
        "gold_laning": float(stat.get("gold_lane_creep") or 0) + float(stat.get("gold_lane_creep_orbs") or 0),
        "gold_neutral": float(stat.get("gold_neutral_creep") or 0) + float(stat.get("gold_neutral_creep_orbs") or 0),
        "gold_bosses": float(stat.get("gold_boss") or 0) + float(stat.get("gold_boss_orb") or 0),
        "gold_treasure": float(stat.get("gold_treasure")or 0) + float(stat.get("gold_source_item_trophy_collector_gold") or 0) +
        float(stat.get("gold_source_item_goose_egg_gold") or 0),
        "gold_denied": float(stat.get("gold_denied") or 0),
        "gold_lost": (float(stat.get("gold_death_loss") or 0)),
        "gold_breakable": float(stat.get("gold_source_breakable_gold") or 0),
        "gold_bonus": float(stat.get("gold_source_team_bonus_gold") or 0),
    }

    for gs in stat.get("gold_sources") or []:
        if not isinstance(gs, dict):
            continue
        src = str(gs.get("source", "")).lower()
        amt = float(gs.get("gold") or 0) + float(gs.get("gold_orbs") or 0)
        if "player" in src or "kill" in src:
            out["gold_players"] += amt
        elif "lane" in src:
            out["gold_laning"] += amt
        elif "neutral" in src:
            out["gold_neutral"] += amt
        elif "boss" in src:
            out["gold_bosses"] += amt
        elif "breakable" in src:
            out["gold_breakable"] += amt
        elif "bonus" in src:
            out["gold_bonus"] += amt
        elif "treasure" in src or "urn" in src:
            out["gold_treasure"] += amt
        elif "deni" in src:
            out["gold_denied"] += amt
        elif "death" in src:
            out["gold_lost"] = -1 * amt

    return out


def get_player_timeseries(
    match_info: dict[str, Any], hero_id: int, team: str
) -> pd.DataFrame:
    target_team = norm_team(team)
    player = next(
        (
            p
            for p in (match_info.get("players") or [])
            if int(p.get("hero_id", -1)) == int(hero_id)
            and norm_team(p.get("team")) == target_team
        ),
        None,
    )
    if player is None:
        return pd.DataFrame()

    rows = []
    for s in player.get("stats") or []:
        ts = s.get("time_stamp_s")
        if ts is None:
            continue
        gold = _extract_gold_breakdown(s)
        rows.append(
            {
                "hero_id": int(hero_id),
                "match_id": int(match_info.get("match_id", 0)),
                "minutes": float(ts) / 60.0,
                "player_kills": float(s.get("kills", s.get("player_kills", 0)) or 0),
                "player_deaths": float(s.get("deaths", s.get("player_deaths", 0)) or 0),
                "player_assists": float(s.get("assists", s.get("player_assists", 0)) or 0),
                "player_net_worth": float(s.get("net_worth", s.get("player_net_worth", 0)) or 0),
                **gold,
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("minutes").reset_index(drop=True)