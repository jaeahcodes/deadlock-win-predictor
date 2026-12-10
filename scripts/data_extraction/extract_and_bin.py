import argparse
import re
import time
from pathlib import Path

import duckdb
import requests
from tqdm import tqdm

MANIFEST_URL = "https://data.deadlock-api.com/v1/manifest.json"


def _natural_sort_key(file_entry: dict) -> tuple:
    key = file_entry["key"]
    name = key.split("/")[-1]
    ts_match = re.search(r"(\d{8}T\d{6}Z)", key)
    ts_part = ts_match.group(1) if ts_match else ""
    kind_rank = 1 if "/delta/" in key else 0
    numeric_parts = [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", name)]
    return (ts_part, kind_rank, numeric_parts)


def extract_and_bin(
    target_matches: int = 1_500_000,
    bin_seconds: int = 60,
    min_start_time: str = "2026-09-01",
    end_buffer_s: int = 90,
    min_duration_s: int = 360,
    drop_abandons: bool = True,
    threads: int = 4,
    memory_limit: str = "8GB",
    max_empty_streak: int = 250,
    out_dir: str = "data/clean_player_ticks_v2",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    Path("data/duckdb_tmp").mkdir(parents=True, exist_ok=True)

    manifest = requests.get(MANIFEST_URL, timeout=30).json()
    public_url = manifest["public_url"]
    files = manifest["tables"]["match_player"]["files"]

    files_sorted = sorted(files, key=_natural_sort_key, reverse=True)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"SET threads = {int(threads)};")
    con.execute("SET preserve_insertion_order = false;")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute("SET temp_directory = 'data/duckdb_tmp';")

    abandon_filter_sql = "AND NOT has_abandon" if drop_abandons else ""
    total_matches = 0
    empty_streak = 0
    pbar = tqdm(files_sorted, desc=f"Extracting >= {min_start_time}", unit="file")

    for f in pbar:
        if total_matches >= target_matches:
            break

        file_stem = Path(f["key"]).stem
        out_file = out_path / f"clean_ticks_{file_stem}.parquet"
        tmp_file = out_path / f"clean_ticks_{file_stem}.parquet.tmp"

        if out_file.exists() and out_file.stat().st_size > 0:
            try:
                n_matches = con.execute(
                    f"SELECT COUNT(DISTINCT match_id) FROM read_parquet('{out_file.as_posix()}')"
                ).fetchone()[0]
                total_matches += n_matches
                if n_matches > 0:
                    empty_streak = 0
                pbar.set_postfix(matches=f"{total_matches:,}/{target_matches:,}", status="cached")
                continue
            except duckdb.Error:
                out_file.unlink(missing_ok=True)

        url = f"{public_url}/{f['key']}"
        tmp_sql = tmp_file.as_posix().replace("'", "''")

        query = f"""
            COPY (
                WITH base AS (
                    SELECT
                        match_id,
                        start_time,
                        duration_s,
                        match_mode,
                        average_badge_team0,
                        average_badge_team1,
                        winning_team,
                        team,
                        won,
                        account_id AS player_account_id,
                        player_slot,
                        hero_id,
                        assigned_lane,
                        abandon_match_time_s,
                        "stats.time_stamp_s" AS ts_arr,
                        "stats.net_worth" AS nw_arr,
                        "stats.gold_player" AS gp_arr,
                        "stats.gold_lane_creep" AS glc_arr,
                        "stats.gold_neutral_creep" AS gnc_arr,
                        "stats.gold_player_orbs" AS gpo_arr,
                        "stats.gold_lane_creep_orbs" AS glco_arr,
                        "stats.gold_neutral_creep_orbs" AS gnco_arr,
                        "stats.gold_boss" AS gb_arr,
                        "stats.gold_boss_orb" AS gbo_arr,
                        "stats.gold_treasure" AS gt_arr,
                        "stats.gold_denied" AS gd_arr,
                        "stats.gold_death_loss" AS gdl_arr,
                        "stats.kills" AS k_arr,
                        "stats.deaths" AS d_arr,
                        "stats.assists" AS a_arr,
                        "stats.creep_kills" AS ck_arr,
                        "stats.neutral_kills" AS nk_arr,
                        "stats.creep_damage" AS cd_arr,
                        "stats.player_damage" AS pd_arr,
                        "stats.neutral_damage" AS nd_arr,
                        "stats.boss_damage" AS bd_arr,
                        "stats.denies" AS den_arr,
                        "stats.player_healing" AS ph_arr,
                        "stats.self_healing" AS sh_arr,
                        "stats.player_damage_taken" AS pdt_arr,
                        "stats.max_health" AS mh_arr,
                        "stats.weapon_power" AS wp_arr,
                        "stats.tech_power" AS tp_arr,
                        "stats.shots_hit" AS shit_arr,
                        "stats.shots_missed" AS smiss_arr,
                        "stats.hero_bullets_hit" AS hbh_arr,
                        "stats.hero_bullets_hit_crit" AS hbhc_arr,
                        "stats.damage_mitigated" AS dm_arr,
                        "stats.level" AS lvl_arr,
                        "stats.player_barriering" AS pb_arr,
                        "stats.teammate_healing" AS th_arr,
                        "stats.teammate_barriering" AS tb_arr,
                        "stats.bullet_kills" AS bk_arr,
                        "stats.melee_kills" AS mk_arr,
                        "stats.ability_kills" AS ak_arr,
                        "stats.headshot_kills" AS hk_arr
                    FROM read_parquet('{url}')
                    WHERE game_mode = 'Normal'
                      AND match_mode IN ('Unranked', 'Ranked')
                      AND COALESCE(not_scored, false) = false
                      AND COALESCE(low_pri_pool, false) = false
                      AND team IN ('Team0', 'Team1')
                      AND winning_team IN ('Team0', 'Team1')
                      AND duration_s >= {int(min_duration_s)}
                      AND start_time >= TIMESTAMPTZ '{min_start_time} 00:00:00+00'
                      AND len("stats.time_stamp_s") > 0
                ),
                match_qc AS (
                    SELECT
                        *,
                        SUM(CASE WHEN team = 'Team0' THEN 1 ELSE 0 END) OVER (PARTITION BY match_id) AS n_t0,
                        SUM(CASE WHEN team = 'Team1' THEN 1 ELSE 0 END) OVER (PARTITION BY match_id) AS n_t1,
                        BOOL_OR(COALESCE(abandon_match_time_s, 0) > 0) OVER (PARTITION BY match_id) AS has_abandon
                    FROM base
                ),
                filtered AS (
                    SELECT * EXCLUDE (n_t0, n_t1, has_abandon)
                    FROM match_qc
                    WHERE n_t0 = 6
                      AND n_t1 = 6
                      {abandon_filter_sql}
                ),
                unnested AS (
                    SELECT
                        match_id,
                        start_time,
                        duration_s,
                        match_mode,
                        average_badge_team0,
                        average_badge_team1,
                        winning_team,
                        team,
                        won,
                        player_account_id,
                        player_slot,
                        hero_id,
                        assigned_lane,
                        abandon_match_time_s,
                        UNNEST(ts_arr) AS raw_ts,
                        UNNEST(nw_arr) AS player_net_worth,
                        UNNEST(gp_arr) AS gold_player,
                        UNNEST(glc_arr) AS gold_lane_creep,
                        UNNEST(gnc_arr) AS gold_neutral_creep,
                        UNNEST(gpo_arr) AS gold_player_orbs,
                        UNNEST(glco_arr) AS gold_lane_creep_orbs,
                        UNNEST(gnco_arr) AS gold_neutral_creep_orbs,
                        UNNEST(gb_arr) AS gold_boss,
                        UNNEST(gbo_arr) AS gold_boss_orb,
                        UNNEST(gt_arr) AS gold_treasure,
                        UNNEST(gd_arr) AS gold_denied,
                        UNNEST(gdl_arr) AS gold_death_loss,
                        UNNEST(k_arr) AS player_kills,
                        UNNEST(d_arr) AS player_deaths,
                        UNNEST(a_arr) AS player_assists,
                        UNNEST(ck_arr) AS creep_kills,
                        UNNEST(nk_arr) AS neutral_kills,
                        UNNEST(cd_arr) AS creep_damage,
                        UNNEST(pd_arr) AS player_damage,
                        UNNEST(nd_arr) AS neutral_damage,
                        UNNEST(bd_arr) AS boss_damage,
                        UNNEST(den_arr) AS player_denies,
                        UNNEST(ph_arr) AS player_healing,
                        UNNEST(sh_arr) AS self_healing,
                        UNNEST(pdt_arr) AS player_damage_taken,
                        UNNEST(mh_arr) AS player_max_health,
                        UNNEST(wp_arr) AS weapon_power,
                        UNNEST(tp_arr) AS tech_power,
                        UNNEST(shit_arr) AS shots_hit,
                        UNNEST(smiss_arr) AS shots_missed,
                        UNNEST(hbh_arr) AS hero_bullets_hit,
                        UNNEST(hbhc_arr) AS hero_bullets_hit_crit,
                        UNNEST(dm_arr) AS damage_mitigated,
                        UNNEST(lvl_arr) AS player_level,
                        UNNEST(pb_arr) AS player_barriering,
                        UNNEST(th_arr) AS teammate_healing,
                        UNNEST(tb_arr) AS teammate_barriering,
                        UNNEST(bk_arr) AS bullet_kills,
                        UNNEST(mk_arr) AS melee_kills,
                        UNNEST(ak_arr) AS ability_kills,
                        UNNEST(hk_arr) AS headshot_kills
                    FROM filtered
                )
                SELECT
                    match_id,
                    team,
                    player_slot,
                    hero_id,
                    CAST(ROUND(raw_ts / {float(bin_seconds)}) * {int(bin_seconds)} AS INTEGER) AS stat_time_stamp_s,
                    ANY_VALUE(start_time) AS start_time,
                    ANY_VALUE(duration_s) AS duration_s,
                    ANY_VALUE(match_mode) AS match_mode,
                    ANY_VALUE(average_badge_team0) AS average_badge_team0,
                    ANY_VALUE(average_badge_team1) AS average_badge_team1,
                    ANY_VALUE(winning_team) AS winning_team,
                    ANY_VALUE(won) AS won,
                    ANY_VALUE(player_account_id) AS player_account_id,
                    ANY_VALUE(assigned_lane) AS assigned_lane,
                    ANY_VALUE(abandon_match_time_s) AS abandon_match_time_s,
                    MAX(player_net_worth) AS player_net_worth,
                    MAX(gold_player) AS gold_player,
                    MAX(gold_lane_creep) AS gold_lane_creep,
                    MAX(gold_neutral_creep) AS gold_neutral_creep,
                    MAX(gold_player_orbs) AS gold_player_orbs,
                    MAX(gold_lane_creep_orbs) AS gold_lane_creep_orbs,
                    MAX(gold_neutral_creep_orbs) AS gold_neutral_creep_orbs,
                    MAX(gold_boss) AS gold_boss,
                    MAX(gold_boss_orb) AS gold_boss_orb,
                    MAX(gold_treasure) AS gold_treasure,
                    MAX(gold_denied) AS gold_denied,
                    MAX(gold_death_loss) AS gold_death_loss,
                    MAX(player_kills) AS player_kills,
                    MAX(player_deaths) AS player_deaths,
                    MAX(player_assists) AS player_assists,
                    MAX(creep_kills) AS creep_kills,
                    MAX(neutral_kills) AS neutral_kills,
                    MAX(creep_damage) AS creep_damage,
                    MAX(player_damage) AS player_damage,
                    MAX(neutral_damage) AS neutral_damage,
                    MAX(boss_damage) AS boss_damage,
                    MAX(player_denies) AS player_denies,
                    MAX(player_healing) AS player_healing,
                    MAX(self_healing) AS self_healing,
                    MAX(player_damage_taken) AS player_damage_taken,
                    MAX(player_max_health) AS player_max_health,
                    MAX(weapon_power) AS weapon_power,
                    MAX(tech_power) AS tech_power,
                    MAX(shots_hit) AS shots_hit,
                    MAX(shots_missed) AS shots_missed,
                    MAX(hero_bullets_hit) AS hero_bullets_hit,
                    MAX(hero_bullets_hit_crit) AS hero_bullets_hit_crit,
                    MAX(damage_mitigated) AS damage_mitigated,
                    MAX(player_level) AS player_level,
                    MAX(player_barriering) AS player_barriering,
                    MAX(teammate_healing) AS teammate_healing,
                    MAX(teammate_barriering) AS teammate_barriering,
                    MAX(bullet_kills) AS bullet_kills,
                    MAX(melee_kills) AS melee_kills,
                    MAX(ability_kills) AS ability_kills,
                    MAX(headshot_kills) AS headshot_kills
                FROM unnested
                WHERE raw_ts IS NOT NULL
                  AND raw_ts > 0
                  AND raw_ts <= duration_s - {int(end_buffer_s)}
                GROUP BY match_id, team, player_slot, hero_id, stat_time_stamp_s
                ORDER BY match_id, team, player_slot, stat_time_stamp_s
            ) TO '{tmp_sql}' (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                COMPRESSION_LEVEL 6,
                ROW_GROUP_SIZE 100000
            );
        """

        succeeded = False
        for attempt in range(3):
            try:
                con.execute(query)
                succeeded = True
                break
            except duckdb.Error as err:
                tmp_file.unlink(missing_ok=True)
                if attempt < 2:
                    time.sleep(3.0 * (attempt + 1))
                else:
                    tqdm.write(f"Skipping {file_stem} after 3 failures: {err}")

        if not succeeded:
            continue

        n_matches = con.execute(
            f"SELECT COUNT(DISTINCT match_id) FROM read_parquet('{tmp_sql}')"
        ).fetchone()[0]

        if n_matches == 0:
            tmp_file.unlink(missing_ok=True)
            if total_matches > 0:
                empty_streak += 1
                if empty_streak >= max_empty_streak:
                    tqdm.write(f"Stopping early after {empty_streak} consecutive empty shards.")
                    break
        else:
            tmp_file.replace(out_file)
            total_matches += n_matches
            empty_streak = 0

        pbar.set_postfix(matches=f"{total_matches:,}/{target_matches:,}", last=n_matches)

    con.close()
    print(f"Done. Approx {total_matches:,} match-file entries written to {out_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-matches", type=int, default=1_500_000)
    parser.add_argument("--bin-seconds", type=int, default=60)
    parser.add_argument("--min-start-time", type=str, default="2026-09-01")
    parser.add_argument("--end-buffer-s", type=int, default=90)
    parser.add_argument("--min-duration-s", type=int, default=360)
    parser.add_argument("--keep-abandons", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-limit", type=str, default="8GB")
    parser.add_argument("--max-empty-streak", type=int, default=250)
    parser.add_argument("--out-dir", type=str, default="data/clean_player_ticks_v2")
    args = parser.parse_args()

    extract_and_bin(
        target_matches=args.target_matches,
        bin_seconds=args.bin_seconds,
        min_start_time=args.min_start_time,
        end_buffer_s=args.end_buffer_s,
        min_duration_s=args.min_duration_s,
        drop_abandons=not args.keep_abandons,
        threads=args.threads,
        memory_limit=args.memory_limit,
        max_empty_streak=args.max_empty_streak,
        out_dir=args.out_dir,
    )