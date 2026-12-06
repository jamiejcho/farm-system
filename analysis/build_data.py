"""Build every data table used by "The Farm System" visualization.

Research question:
    Since the 2021 transfer rule changes, have mid-major programs become a
    farm system for the power conferences, and does anyone actually win?

Run from the project root:
    .venv/bin/python analysis/build_data.py

Reads the Parquet files in "NCAA Women's Basketball Data Files 2026/" and
writes CSV/JSON tables to data/. All definitions live in the constants below.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "NCAA Women's Basketball Data Files 2026"
OUT = ROOT / "data"

# --- Frozen definitions -----------------------------------------------------
# Power tier: ACC, Big East, Big Ten, Big 12, Pac-12, SEC (ESPN conference ids),
# assigned per season from each team's home-game conference, so realignment is
# handled season by season.
POWER_CONF_IDS = (2, 4, 7, 8, 21, 23)
# Player box scores cover >=97.5% of D1 games from 2017 on (2.5% to 0% missing).
FIRST_PLAYER_SEASON = 2017
# A "star" is her team's leading scorer with at least this many points.
STAR_MIN_POINTS = 250
# Window for outcome comparisons (the post-2021 transfer era).
ERA_START = 2022
# Margin cap for the blowout-robust rating.
RATING_CAP = 25
PURDUE = 2509
BIG_TEN = 7


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for table in ["games", "game_box", "teams"]:
        path = str(RAW / f"{table}.parquet").replace("'", "''")
        con.execute(f"create view {table} as select * from read_parquet('{path}')")
    return con


def build_base_tables(con: duckdb.DuckDBPyConnection) -> None:
    power = ", ".join(str(i) for i in POWER_CONF_IDS)

    # One row per D1 team-season with its conference and tier.
    con.execute(f"""
        create table tier as
        select t.season, t.team_id, t.conf_id,
               case when t.conf_id in ({power}) then 'power' else 'mid' end as tier,
               tm.team as team, tm.display_name, tm.color
        from (select season, home_id as team_id, mode(home_conference_id) as conf_id
              from games where home_conference_id is not null group by all) t
        join teams tm using (team_id)
    """)

    # Completed D1-vs-D1 games (exhibitions excluded).
    con.execute("""
        create table d1_games as
        select g.game_id, g.season, g.season_type, g.home_id, g.away_id,
               g.neutral_site, g.home_score - g.away_score as margin
        from games g
        join tier h on h.team_id = g.home_id and h.season = g.season
        join tier a on a.team_id = g.away_id and a.season = g.season
        where g.status_type_completed and g.home_score + g.away_score > 0
          and g.type_abbreviation is distinct from 'EXH'
    """)

    # Team-season results from D1 games (regular season + postseason).
    con.execute("""
        create table team_results as
        select season, team_id, count(*) as games, sum(win) as wins,
               count(*) - sum(win) as losses, avg(margin) as margin
        from (select season, home_id as team_id, (margin > 0)::int as win, margin from d1_games
              union all
              select season, away_id, (margin < 0)::int, -margin from d1_games)
        group by all
    """)

    # Player-season lines at each D1 team they played for.
    con.execute(f"""
        create table player_team_season as
        select b.season, b.athlete_id, any_value(b.athlete_display_name) as name, b.team_id,
               sum(try_cast(b.minutes as double)) as minutes, sum(b.points) as points,
               count(*) as games
        from game_box b
        join tier t on t.team_id = b.team_id and t.season = b.season
        where b.season >= {FIRST_PLAYER_SEASON} and b.season_type in (2, 3)
          and b.did_not_play is not true and try_cast(b.minutes as double) > 0
        group by b.season, b.athlete_id, b.team_id
    """)

    # One row per player-season at her primary team (most minutes), with her
    # scoring rank among players whose primary team is the same.
    con.execute("""
        create table player_season as
        with primary_team as (
            select * from player_team_season
            qualify row_number() over (partition by season, athlete_id order by minutes desc) = 1)
        select p.*, t.tier, t.conf_id,
               rank() over (partition by p.season, p.team_id order by p.points desc) as scoring_rank
        from primary_team p join tier t using (season, team_id)
    """)

    # Player in consecutive seasons. moved = primary team changed.
    con.execute("""
        create table moves as
        select a.athlete_id, a.name, b.season,
               a.team_id as from_team, a.tier as from_tier, a.conf_id as from_conf,
               b.team_id as to_team, b.tier as to_tier, b.conf_id as to_conf,
               a.team_id <> b.team_id as moved,
               a.scoring_rank as from_rank, a.points as from_points,
               a.points / a.games as ppg_before, a.minutes / a.games as mpg_before,
               b.points / b.games as ppg_after, b.minutes / b.games as mpg_after,
               40.0 * a.points / a.minutes as p40_before, 40.0 * b.points / b.minutes as p40_after,
               b.games as games_after
        from player_season a
        join player_season b on b.athlete_id = a.athlete_id and b.season = a.season + 1
    """)

    # Each team's share of minutes from incoming transfers and returning players.
    con.execute("""
        create table roster_mix as
        select b.season, b.team_id,
               sum(case when a.team_id <> b.team_id then b.minutes else 0 end) / sum(b.minutes) as transfer_share,
               sum(case when a.team_id <> b.team_id and a.tier = 'mid' then b.minutes else 0 end) / sum(b.minutes) as from_mid_share,
               sum(case when a.team_id = b.team_id then b.minutes else 0 end) / sum(b.minutes) as returning_share
        from player_season b
        left join player_season a on a.athlete_id = b.athlete_id and a.season = b.season - 1
        where b.season > {first}
        group by all
    """.format(first=FIRST_PLAYER_SEASON))


def star_exodus(con) -> pd.DataFrame:
    """Where each season's mid-major (and power) leading scorers played next season."""
    return con.execute(f"""
        with stars as (
            select s.season + 1 as season, s.tier, m.athlete_id is not null as returned,
                   coalesce(m.moved, false) as moved, coalesce(m.moved and m.to_tier = 'power', false) as moved_up
            from player_season s
            left join moves m on m.athlete_id = s.athlete_id and m.season = s.season + 1
            where s.scoring_rank = 1 and s.points >= {STAR_MIN_POINTS}
              and s.season < (select max(season) from player_season))
        select season, tier,
               count(*) as stars, sum(returned::int)::int as returned,
               sum(moved::int) as moved, sum(moved_up::int) as moved_up,
               round(100.0 * sum(moved::int) / sum(returned::int), 1) as pct_moved_of_returning,
               round(100.0 * sum(moved_up::int) / sum(returned::int), 1) as pct_up_of_returning,
               round(100.0 * sum(moved::int) / count(*), 1) as pct_moved_of_all,
               round(100.0 * sum(moved_up::int) / count(*), 1) as pct_up_of_all
        from stars group by all order by tier, season
    """).df()


def transfer_flows(con) -> pd.DataFrame:
    """All D1-to-D1 transfers by season and tier direction."""
    return con.execute("""
        select season, from_tier, to_tier, count(*) as transfers,
               sum((from_rank = 1)::int) as leading_scorers
        from moves where moved group by all order by season, from_tier, to_tier
    """).df()


def star_movers(con) -> pd.DataFrame:
    """Every mid-major leading scorer who moved up to a power team."""
    return con.execute(f"""
        select m.season, m.name, f.team as from_team, f.conf_id as from_conf,
               t.team as to_team, t.conf_id as to_conf, t.color as to_color,
               round(ppg_before, 1) as ppg_before, round(ppg_after, 1) as ppg_after,
               round(mpg_before, 1) as mpg_before, round(mpg_after, 1) as mpg_after,
               games_after
        from moves m
        join tier f on f.team_id = m.from_team and f.season = m.season - 1
        join tier t on t.team_id = m.to_team and t.season = m.season
        where m.moved and m.from_tier = 'mid' and m.to_tier = 'power'
          and m.from_rank = 1 and m.from_points >= {STAR_MIN_POINTS}
        order by m.season, ppg_before desc
    """).df()


def team_ratings(con) -> pd.DataFrame:
    """Schedule-adjusted margin ratings (simple rating system) per season.

    Solves margin = rating_home - rating_away + home_edge * (not neutral) by least
    squares over regular-season D1 games, with ratings summing to zero. A
    capped variant clips margins at +/-RATING_CAP so blowouts can't dominate.
    """
    games = con.execute("""
        select season, home_id, away_id, margin, (not neutral_site)::int as home_court
        from d1_games where season_type = 2
    """).df()
    tiers = con.execute("select season, team_id, team, conf_id, tier from tier").df()
    rows = []
    for season, g in games.groupby("season"):
        ids = np.unique(np.concatenate([g.home_id.values, g.away_id.values]))
        index = {t: i for i, t in enumerate(ids)}
        n = len(ids)
        X = np.zeros((len(g) + 1, n + 1))
        X[np.arange(len(g)), [index[t] for t in g.home_id]] = 1
        X[np.arange(len(g)), [index[t] for t in g.away_id]] = -1
        X[np.arange(len(g)), n] = g.home_court.values
        X[-1, :n] = 1  # identification: ratings sum to zero
        result = {"season": season, "team_id": ids}
        for name, y in [("rating", g.margin.values),
                        ("rating_capped", np.clip(g.margin.values, -RATING_CAP, RATING_CAP))]:
            coef = np.linalg.lstsq(X, np.append(y, 0.0), rcond=None)[0]
            result[name] = coef[:n]
        rows.append(pd.DataFrame(result))
    ratings = pd.concat(rows).merge(tiers, on=["season", "team_id"])
    return ratings.round({"rating": 2, "rating_capped": 2}).sort_values(["season", "rating"], ascending=[True, False])


def gap_by_season(ratings: pd.DataFrame) -> pd.DataFrame:
    out = []
    for season, r in ratings.groupby("season"):
        row = {"season": season}
        for col, suffix in [("rating", ""), ("rating_capped", "_capped")]:
            power, mid = r[r.tier == "power"][col], r[r.tier == "mid"][col]
            top50 = r.nlargest(50, col)
            row["gap" + suffix] = round(power.mean() - mid.mean(), 2)
            row["mid_in_top50" + suffix] = int((top50.tier == "mid").sum())
            row["median_power_minus_25th_mid" + suffix] = round(power.median() - mid.nlargest(25).iloc[-1], 2)
        out.append(row)
    return pd.DataFrame(out)


def player_outcomes(con) -> pd.DataFrame:
    """Next-season change for mid-major leading scorers, by where they went."""
    return con.execute(f"""
        select case when not moved then 'stayed'
                    when to_tier = 'power' then 'moved up to power'
                    else 'moved to another mid-major' end as path,
               count(*) as players,
               round(avg(ppg_before), 1) as ppg_before, round(avg(ppg_after), 1) as ppg_after,
               round(avg(ppg_after - ppg_before), 1) as change_ppg,
               round(avg(mpg_after - mpg_before), 1) as change_mpg,
               round(avg(p40_after - p40_before), 1) as change_pts_per_40,
               round(100 * avg((ppg_after >= 0.8 * ppg_before)::int), 0) as pct_kept_80pct_scoring
        from moves
        where from_tier = 'mid' and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
          and season >= {ERA_START} and games_after >= 10
        group by all order by players desc
    """).df()


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ coef
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * resid.var(ddof=X.shape[1]))
    return coef, se


def paradox(con) -> dict:
    """Who wins? Fallout for mid-majors; gain for power importers."""
    fallout = con.execute(f"""
        with fate as (
            select s.season, s.team_id,
                   case when m.athlete_id is null then 'star left D1 (graduated or turned pro)'
                        when not m.moved then 'kept star'
                        when m.to_tier = 'power' then 'lost star to a power team'
                        else 'lost star to another mid-major' end as fate
            from player_season s
            left join moves m on m.athlete_id = s.athlete_id and m.season = s.season + 1
            where s.tier = 'mid' and s.scoring_rank = 1 and s.points >= {STAR_MIN_POINTS}
              and s.season between {ERA_START - 1} and (select max(season) - 1 from player_season))
        select fate, count(*) as teams,
               round(avg(r0.margin), 1) as margin_before, round(avg(r1.margin), 1) as margin_after,
               round(avg(r1.margin - r0.margin), 2) as change,
               round(stddev(r1.margin - r0.margin) / sqrt(count(*)), 2) as se
        from fate
        join team_results r0 on r0.team_id = fate.team_id and r0.season = fate.season
        join team_results r1 on r1.team_id = fate.team_id and r1.season = fate.season + 1
        group by all order by change desc
    """).df()

    importers = con.execute(f"""
        with imports as (
            select season, to_team as team_id, count(*) as stars_in from moves
            where moved and from_tier = 'mid' and to_tier = 'power'
              and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
            group by all)
        select t.season, t.team_id, coalesce(i.stars_in, 0) > 0 as imported,
               r0.margin as margin_before, r1.margin as margin_after
        from tier t
        left join imports i using (season, team_id)
        join team_results r1 on r1.team_id = t.team_id and r1.season = t.season
        join team_results r0 on r0.team_id = t.team_id and r0.season = t.season - 1
        where t.tier = 'power' and t.season >= {ERA_START}
    """).df()
    coef, se = ols(np.column_stack([importers.imported.astype(float), importers.margin_before]),
                   importers.margin_after.values)

    mix = con.execute(f"""
        select m.season, m.team_id, t.conf_id, m.transfer_share,
               r0.margin as margin_before, r1.margin as margin_after
        from roster_mix m
        join tier t using (season, team_id)
        join team_results r1 on r1.team_id = m.team_id and r1.season = m.season
        join team_results r0 on r0.team_id = m.team_id and r0.season = m.season - 1
        where t.tier = 'power' and m.season >= {ERA_START}
    """).df()
    reverse = {}
    for label, d in [("big_ten_latest", mix[(mix.conf_id == BIG_TEN) & (mix.season == mix.season.max())]),
                     ("all_power_era", mix)]:
        c, s = ols(np.column_stack([d.transfer_share * 10, d.margin_before]), d.margin_after.values)
        reverse[label] = {
            "teams": len(d),
            "corr_transfer_share_vs_this_season_margin": round(float(np.corrcoef(d.transfer_share, d.margin_after)[0, 1]), 2),
            "corr_transfer_share_vs_last_season_margin": round(float(np.corrcoef(d.transfer_share, d.margin_before)[0, 1]), 2),
            "margin_per_10pt_transfer_share_controlling_last_season": round(float(c[1]), 2),
            "se": round(float(s[1]), 2),
        }

    return {
        "mid_major_fallout": fallout.to_dict(orient="records"),
        "power_importers": {
            "team_seasons": len(importers),
            "importer_team_seasons": int(importers.imported.sum()),
            "effect_on_margin_controlling_last_season": round(float(coef[1]), 2),
            "se": round(float(se[1]), 2),
            "margin_persistence": round(float(coef[2]), 2),
        },
        "transfer_share_vs_winning": reverse,
    }


def purdue(con) -> dict[str, pd.DataFrame]:
    seasons = con.execute(f"""
        select r.season, r.wins, r.losses, round(r.margin, 1) as margin,
               round(m.transfer_share, 3) as transfer_share, round(m.returning_share, 3) as returning_share
        from team_results r left join roster_mix m using (season, team_id)
        where r.team_id = {PURDUE} order by season
    """).df()
    transfers = con.execute(f"""
        select m.season, case when m.to_team = {PURDUE} then 'in' else 'out' end as direction,
               m.name, case when m.to_team = {PURDUE} then f.team else t.team end as other_team,
               case when m.to_team = {PURDUE} then m.from_tier else m.to_tier end as other_tier,
               round(m.ppg_before, 1) as ppg_before, round(m.ppg_after, 1) as ppg_after,
               round(m.mpg_after, 1) as mpg_after, m.from_rank = 1 as was_leading_scorer
        from moves m
        join tier f on f.team_id = m.from_team and f.season = m.season - 1
        join tier t on t.team_id = m.to_team and t.season = m.season
        where m.moved and {PURDUE} in (m.from_team, m.to_team) and m.season >= {ERA_START}
        order by m.season, direction, m.ppg_before desc
    """).df()
    big_ten = con.execute(f"""
        select t.team, r.season, r.wins, r.losses, round(r.margin, 1) as margin,
               round(m.transfer_share, 3) as transfer_share, round(m.from_mid_share, 3) as from_mid_share,
               round(r0.margin, 1) as margin_last_season
        from tier t
        join team_results r using (season, team_id)
        join roster_mix m using (season, team_id)
        left join team_results r0 on r0.team_id = t.team_id and r0.season = t.season - 1
        where t.conf_id = {BIG_TEN} and t.season >= {ERA_START}
        order by r.season, m.transfer_share desc
    """).df()
    return {"purdue_seasons": seasons, "purdue_transfers": transfers, "big_ten_roster_mix": big_ten}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    con = connect()
    build_base_tables(con)

    tables = {
        "star_exodus": star_exodus(con),
        "transfer_flows": transfer_flows(con),
        "star_movers": star_movers(con),
        "player_outcomes": player_outcomes(con),
    }
    ratings = team_ratings(con)
    tables["team_ratings"] = ratings
    tables["gap_by_season"] = gap_by_season(ratings)
    tables.update(purdue(con))
    tables["conferences"] = con.execute("""
        select distinct conference_id as conf_id, conference_short_name as conference
        from teams order by conf_id
    """).df()

    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(df)} rows")

    findings = paradox(con)
    findings["definitions"] = {
        "power_conference_ids": list(POWER_CONF_IDS),
        "first_player_season": FIRST_PLAYER_SEASON,
        "star": f"team's leading scorer with >= {STAR_MIN_POINTS} points (regular season + postseason)",
        "transfer": "primary team (most minutes) differs between consecutive seasons, both D1",
        "era_start": ERA_START,
        "rating_cap": RATING_CAP,
        "season": "labelled by the year it ends (2026 = 2025-26)",
    }
    (OUT / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    print("findings.json written")


if __name__ == "__main__":
    main()
