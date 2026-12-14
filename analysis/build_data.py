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
# UConn spent 2013-14 to 2019-20 in the American Athletic Conference while
# remaining the sport's dominant program (three titles in that span). Counting
# it as a mid-major would distort every comparison, so it is power throughout.
ALWAYS_POWER_TEAM_IDS = (41,)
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
    always = ", ".join(str(i) for i in ALWAYS_POWER_TEAM_IDS)

    # One row per D1 team-season with its conference and tier.
    con.execute(f"""
        create table tier as
        select t.season, t.team_id, t.conf_id,
               case when t.conf_id in ({power}) or t.team_id in ({always}) then 'power' else 'mid' end as tier,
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
               a.scoring_rank as from_rank, a.points as from_points, b.points as to_points,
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
        order by m.season, ppg_before desc, m.name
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
            # The top of each tier, roughly the teams that meet in the NCAA tournament.
            row["top16_power_minus_top30_mid" + suffix] = round(power.nlargest(16).mean() - mid.nlargest(30).mean(), 2)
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


def turnover_table(con) -> None:
    """Share of last season's minutes (primary team) a team lost before this season.

    gone: players not in D1 the next season (mostly graduations, settled before
    any import). lost: gone plus players who transferred out (some of those may
    have left because a star was arriving). The *_nostar versions leave out the
    team's leading scorer, so the mid-major star herself isn't controlled away.
    """
    con.execute("""
        create or replace table turnover as
        select a.season + 1 as season, a.team_id,
               coalesce(sum(a.minutes) filter (where m.athlete_id is null or m.moved), 0) / sum(a.minutes) as lost,
               coalesce(sum(a.minutes) filter (where m.athlete_id is null), 0) / sum(a.minutes) as gone,
               coalesce(sum(a.minutes) filter ((m.athlete_id is null or m.moved) and a.scoring_rank <> 1), 0) / sum(a.minutes) as lost_nostar,
               coalesce(sum(a.minutes) filter (where m.athlete_id is null and a.scoring_rank <> 1), 0) / sum(a.minutes) as gone_nostar
        from player_season a
        left join moves m on m.athlete_id = a.athlete_id and m.season = a.season + 1
        group by all
    """)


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

    # Same measure for every group: next-season change in margin, adjusted to a
    # common starting margin and a common share of last season's minutes lost to
    # players who left D1, mostly graduations settled before any transfer (each
    # group's own intercept, shared slopes, centred at the tier mean). The
    # mid-major star's own minutes are left out of that share.
    turnover_table(con)
    fate_rows = con.execute(f"""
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
        select fate.team_id, fate, r0.margin as margin_before, r1.margin as margin_after,
               coalesce(l.gone_nostar, 0) as turnover
        from fate
        join team_results r0 on r0.team_id = fate.team_id and r0.season = fate.season
        join team_results r1 on r1.team_id = fate.team_id and r1.season = fate.season + 1
        left join turnover l on l.team_id = fate.team_id and l.season = fate.season + 1
    """).df()

    def adjusted(df: pd.DataFrame, group: str, n_boot: int = 2000) -> list[dict]:
        df = df.reset_index(drop=True)
        groups = sorted(df[group].unique())

        def fit(d: pd.DataFrame) -> np.ndarray:
            D = np.column_stack([(d[group] == g).astype(float) for g in groups])
            X = np.column_stack([D, d.margin_before - d.margin_before.mean(), d.turnover - d.turnover.mean()])
            return np.linalg.lstsq(X, (d.margin_after - d.margin_before).values, rcond=None)[0][:len(groups)]

        D = np.column_stack([(df[group] == g).astype(float) for g in groups])
        X = np.column_stack([D, df.margin_before - df.margin_before.mean(), df.turnover - df.turnover.mean()])
        y = (df.margin_after - df.margin_before).values
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ coef
        se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * resid.var(ddof=X.shape[1]))
        # 95% intervals from resampling whole teams (a team appears in several seasons).
        teams = df.team_id.unique()
        idx = {t: np.flatnonzero(df.team_id.values == t) for t in teams}
        rng = np.random.default_rng(2026)
        boots = np.array([fit(df.iloc[np.concatenate([idx[t] for t in rng.choice(teams, len(teams))])])
                          for _ in range(n_boot)])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        return [{"group": str(g), "teams": int(D[:, i].sum()), "adjusted_change": round(float(coef[i]), 2),
                 "se": round(float(se[i]), 2), "ci95": [round(float(lo[i]), 2), round(float(hi[i]), 2)]}
                for i, g in enumerate(groups)]

    importers = con.execute(f"""
        with imports as (
            select season, to_team as team_id, count(*) as stars_in from moves
            where moved and from_tier = 'mid' and to_tier = 'power'
              and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
            group by all)
        select t.season, t.team_id, coalesce(i.stars_in, 0) > 0 as imported,
               r0.margin as margin_before, r1.margin as margin_after, coalesce(l.gone, 0) as turnover
        from tier t
        left join imports i using (season, team_id)
        join team_results r1 on r1.team_id = t.team_id and r1.season = t.season
        join team_results r0 on r0.team_id = t.team_id and r0.season = t.season - 1
        left join turnover l on l.team_id = t.team_id and l.season = t.season
        where t.tier = 'power' and t.season >= {ERA_START}
    """).df()
    coef, se = ols(np.column_stack([importers.imported.astype(float), importers.margin_before]),
                   importers.margin_after.values)
    adjusted_rows = (adjusted(fate_rows, "fate")
                     + adjusted(importers.assign(g=np.where(importers.imported, "power team imported a star",
                                                                 "power team did not import a star")), "g"))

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
        "adjusted_change_by_group": adjusted_rows,
    }


def purdue(con) -> dict[str, pd.DataFrame]:
    seasons = con.execute(f"""
        select r.season, r.wins, r.losses, round(r.margin, 1) as margin,
               round(m.transfer_share, 3) as transfer_share, round(m.returning_share, 3) as returning_share,
               round(m.from_mid_share, 3) as from_mid_share,
               round(m.transfer_share - m.from_mid_share, 3) as from_power_share,
               -- Minutes from players with no D1 season the year before: mostly freshmen,
               -- plus redshirts, players who sat out and arrivals from outside D1.
               round(1 - m.transfer_share - m.returning_share, 3) as new_to_d1_share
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
        order by m.season, direction, m.ppg_before desc, m.name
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
        order by r.season, m.transfer_share desc, t.team
    """).df()
    # What a Big Ten team's margin "should" be given last season's, fitted on every
    # Big Ten team-season since 2021-22, so Purdue's seasons can be read against
    # ordinary bounce-back (regression to the mean).
    fit = big_ten.dropna(subset=["margin_last_season"])
    c, _ = ols(fit[["margin_last_season"]].values, fit.margin.values)
    big_ten["expected_margin"] = (c[0] + c[1] * big_ten.margin_last_season).round(1)
    big_ten["vs_expected"] = (big_ten.margin - big_ten.expected_margin).round(1)
    big_ten["margin_rank"] = big_ten.groupby("season").margin.rank(ascending=False, method="min").astype(int)
    big_ten["teams_in_conf"] = big_ten.groupby("season").team.transform("count")
    pu = big_ten[big_ten.team == "Purdue"][["season", "expected_margin", "vs_expected", "margin_rank", "teams_in_conf"]]
    seasons = seasons.merge(pu, on="season", how="left")
    return {"purdue_seasons": seasons, "purdue_transfers": transfers, "big_ten_roster_mix": big_ten}


def ncaa_tournament(con) -> pd.DataFrame:
    """Mid-majors in the NCAA tournament: wins vs. power teams and Sweet 16 places.

    Sweet 16 = at least two wins outside the First Four, so it doesn't depend on
    how ESPN labelled each round (labels changed over the years).
    """
    con.execute("""
        create or replace table ncaa as
        select season, home_id, away_id, home_score > away_score as home_won,
               notes_headline ilike '%first four%' as first_four
        from games
        where season_type = 3 and status_type_completed
          and notes_headline ilike 'NCAA Women''s%Championship%'
    """)
    return con.execute("""
        with sides as (
            select season, home_id as team_id, away_id as opp_id, home_won as won, first_four from ncaa
            union all
            select season, away_id, home_id, not home_won, first_four from ncaa),
        x as (
            select s.*, a.tier, b.tier as opp_tier, a.team
            from sides s
            join tier a on a.team_id = s.team_id and a.season = s.season
            join tier b on b.team_id = s.opp_id and b.season = s.season),
        runs as (
            select season, team_id, team, tier, sum((won and not first_four)::int) as wins
            from x group by all)
        select x.season,
               count(distinct x.team_id) filter (where x.tier = 'mid') as mid_teams,
               sum(x.won::int) filter (where x.tier = 'mid' and x.opp_tier = 'power')::int as mid_wins_vs_power,
               count(*) filter (where x.tier = 'mid' and x.opp_tier = 'power') as mid_games_vs_power,
               (select count(*) from runs r where r.season = x.season and r.tier = 'mid' and r.wins >= 2) as mid_sweet16,
               (select string_agg(team, ', ' order by team) from runs r
                 where r.season = x.season and r.tier = 'mid' and r.wins >= 2) as mid_sweet16_teams
        from x group by x.season order by x.season
    """).df()


def tournament_expected(con) -> pd.DataFrame:
    """Mid-major wins vs. power teams in the NCAA tournament, actual vs. expected.

    Expected wins come from each matchup's regular-season rating difference, through a
    logistic curve fitted on all regular-season D1 games (rating difference plus home
    court). Tournament games are treated as neutral; early rounds are often hosted by
    higher seeds, so this slightly flatters the mid-majors' expected wins in every era.
    The data has no seeds, so this is the stand-in for a seed-adjusted check.
    """
    reg = con.execute("""
        select rh.rating - ra.rating as diff, (g.home_score > g.away_score)::int as w,
               1 - coalesce(g.neutral_site, false)::int as home
        from games g
        join ratings rh on rh.team_id = g.home_id and rh.season = g.season
        join ratings ra on ra.team_id = g.away_id and ra.season = g.season
        where g.season_type = 2 and g.status_type_completed
    """).df()
    X, y, b = reg[["diff", "home"]].to_numpy(float), reg.w.to_numpy(float), np.zeros(2)
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
    t = con.execute("""
        with s as (
            select season, home_id as t, away_id as o, home_won::int as w from ncaa
            union all
            select season, away_id, home_id, (not home_won)::int from ncaa)
        select s.season, s.w, a.rating - b.rating as diff
        from s
        join tier ta on ta.team_id = s.t and ta.season = s.season
        join tier tb on tb.team_id = s.o and tb.season = s.season
        join ratings a on a.team_id = s.t and a.season = s.season
        join ratings b on b.team_id = s.o and b.season = s.season
        where ta.tier = 'mid' and tb.tier = 'power'
    """).df()
    t["expected"] = 1 / (1 + np.exp(-b[0] * t["diff"]))
    out = t.groupby("season").agg(games=("w", "size"), wins=("w", "sum"),
                                  expected_wins=("expected", "sum"), avg_rating_diff=("diff", "mean")).reset_index()
    return out.round({"expected_wins": 1, "avg_rating_diff": 1})


def talent_exchange(con) -> pd.DataFrame:
    """Scoring mid-majors send up vs. scoring they get back from power transfers.

    sent_up: points the mid-to-power transfers scored at their mid-major the season before.
    got_back: points the power-to-mid transfers scored at their new mid-major.
    Both are measured in mid-major games, so they are comparable.

    Season totals are distorted when one of the two seasons is short: 2020-21
    (COVID-19) averaged about 21 games per mid-major against 28-30 in other
    seasons, which shrinks the points sent up into 2021-22. The per-game version
    (each player's points per game, summed) is not affected, so the site uses it.
    """
    exchange = con.execute("""
        select season,
               count(*) filter (where from_tier = 'mid' and to_tier = 'power') as players_up,
               count(*) filter (where from_tier = 'power' and to_tier = 'mid') as players_down,
               sum(from_points) filter (where from_tier = 'mid' and to_tier = 'power')::int as points_sent_up,
               sum(to_points) filter (where from_tier = 'power' and to_tier = 'mid')::int as points_got_back,
               round(sum(ppg_before) filter (where from_tier = 'mid' and to_tier = 'power'), 1) as ppg_sent_up,
               round(sum(ppg_after) filter (where from_tier = 'power' and to_tier = 'mid'), 1) as ppg_got_back,
               round(avg(ppg_before) filter (where from_tier = 'power' and to_tier = 'mid'), 1) as down_ppg_before,
               round(avg(ppg_after) filter (where from_tier = 'power' and to_tier = 'mid'), 1) as down_ppg_after
        from moves where moved and season >= 2018
        group by season order by season
    """).df()
    mid_points = con.execute("""
        select season + 1 as season, sum(points)::int as mid_points_season_before
        from player_season where tier = 'mid' group by all
    """).df()
    return (exchange.merge(mid_points, on="season")
            .assign(got_back_per_point_sent=lambda d: (d.points_got_back / d.points_sent_up).round(2),
                    got_back_per_ppg_sent=lambda d: (d.ppg_got_back / d.ppg_sent_up).round(2),
                    pct_sent_up=lambda d: (100 * d.points_sent_up / d.mid_points_season_before).round(1),
                    pct_got_back=lambda d: (100 * d.points_got_back / d.mid_points_season_before).round(1)))


def mover_stage(con) -> pd.DataFrame:
    """What movers gain: team strength and NCAA tournament appearances, before vs. after."""
    return con.execute(f"""
        with rk as (select season, team_id, rank() over (partition by season order by rating desc) as rk from ratings),
        nt as (select distinct season, home_id as team_id from ncaa union select distinct season, away_id from ncaa),
        p as (
            select case when moved then 'moved up to power' else 'stayed' end as path, m.*
            from moves m
            where from_tier = 'mid' and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
              and season >= {ERA_START} and games_after >= 10
              and (not moved or to_tier = 'power'))
        select path, count(*) as players,
               median(r0.rk)::int as median_team_rank_before, median(r1.rk)::int as median_team_rank_after,
               round(100 * avg((n0.team_id is not null)::int))::int as pct_ncaa_before,
               round(100 * avg((n1.team_id is not null)::int))::int as pct_ncaa_after
        from p
        join rk r0 on r0.team_id = p.from_team and r0.season = p.season - 1
        join rk r1 on r1.team_id = p.to_team and r1.season = p.season
        left join nt n0 on n0.team_id = p.from_team and n0.season = p.season - 1
        left join nt n1 on n1.team_id = p.to_team and n1.season = p.season
        group by path order by path
    """).df()


def robustness(con, ratings: pd.DataFrame) -> dict:
    """Checks that answer the obvious objections; reported in findings.json and on the page."""
    base = f"from_tier = 'mid' and from_rank = 1 and from_points >= {STAR_MIN_POINTS} and season >= {ERA_START} and games_after >= 10"
    matched = con.execute(f"""
        select case when ppg_before < 14 then 'under 14' when ppg_before < 17 then '14-17'
                    when ppg_before < 20 then '17-20' else '20+' end as ppg_before_band,
               case when not moved then 'stayed' when to_tier = 'power' then 'moved up' else 'moved to mid-major' end as path,
               count(*) as players, round(avg(ppg_after - ppg_before), 1) as change_ppg
        from moves where {base} group by all order by 1, 2
    """).df()
    second = con.execute(f"""
        select count(*) as players, round(avg(a.ppg_before), 1) as ppg_mid_major,
               round(avg(a.ppg_after), 1) as ppg_year1, round(avg(b.ppg_after), 1) as ppg_year2
        from moves a join moves b on b.athlete_id = a.athlete_id and b.season = a.season + 1 and not b.moved
        where a.moved and a.to_tier = 'power' and a.{base.replace(" and ", " and a.")}
    """).df()
    excluded = con.execute(f"""
        select count(*) as players, round(avg(ppg_after), 1) as ppg_after from moves
        where moved and to_tier = 'power' and {base.replace("games_after >= 10", "games_after < 10")}
    """).df()
    # Share of movers whose first power-school season was also their last in D1
    # (the final season is excluded: its movers can't have a next season yet).
    one_season = con.execute(f"""
        select count(*) as players, round(100 * avg((nxt.athlete_id is null)::int))::int as pct_one_season_only
        from moves m left join player_season nxt on nxt.athlete_id = m.athlete_id and nxt.season = m.season + 1
        where m.moved and m.to_tier = 'power' and m.{base.replace(" and ", " and m.")}
          and m.season < (select max(season) from player_season)
    """).df()
    dose = con.execute(f"""
        with lost as (
            select a.season + 1 as season, a.team_id,
                   coalesce(sum(a.minutes) filter (where m.moved and m.to_tier = 'power'), 0) / sum(a.minutes) as to_power,
                   coalesce(sum(a.minutes) filter (where m.moved and m.to_tier = 'mid'), 0) / sum(a.minutes) as to_mid,
                   coalesce(sum(a.minutes) filter (where m.athlete_id is null), 0) / sum(a.minutes) as left_d1
            from player_season a
            left join moves m on m.athlete_id = a.athlete_id and m.season = a.season + 1
            where a.tier = 'mid' group by all)
        select l.*, r0.margin as margin_before, r1.margin as margin_after from lost l
        join tier t on t.team_id = l.team_id and t.season = l.season and t.tier = 'mid'
        join team_results r0 on r0.team_id = l.team_id and r0.season = l.season - 1
        join team_results r1 on r1.team_id = l.team_id and r1.season = l.season
        where l.season >= {ERA_START}
    """).df()
    c, s = ols(np.column_stack([dose.to_power * 10, dose.to_mid * 10, dose.left_d1 * 10, dose.margin_before]),
               dose.margin_after.values)
    # Gap with tier membership frozen at 2021-22 and only teams rated in every season since 2016-17.
    r = ratings[ratings.season >= FIRST_PLAYER_SEASON]
    every = r.groupby("team_id").season.nunique()
    keep = every[every == r.season.nunique()].index
    frozen = r[r.season == ERA_START].set_index("team_id").tier
    f = r[r.team_id.isin(keep)].assign(tier=lambda d: d.team_id.map(frozen))
    fixed_gap = (f[f.tier == "power"].groupby("season").rating.mean() - f[f.tier == "mid"].groupby("season").rating.mean()).round(1)
    return {
        "matched_by_scoring": matched.to_dict(orient="records"),
        "second_season_at_power_school": second.to_dict(orient="records")[0],
        "movers_one_season_at_power_school": one_season.to_dict(orient="records")[0],
        "movers_excluded_under_10_games": excluded.to_dict(orient="records")[0],
        "dose_response_margin_per_10pct_minutes_lost": {
            "team_seasons": len(dose),
            "to_power": [round(float(c[1]), 2), round(float(s[1]), 2)],
            "to_mid_major": [round(float(c[2]), 2), round(float(s[2]), 2)],
            "left_d1": [round(float(c[3]), 2), round(float(s[3]), 2)],
        },
        "gap_fixed_membership": {"teams": int(len(keep)), "by_season": {int(k): float(v) for k, v in fixed_gap.items()}},
    }


def page_checks(con) -> dict:
    """Numbers quoted on the page that no table above holds: transfer shares by tier,
    and the star exodus under a Power Four tier and two other definitions of a star."""
    shares = con.execute("""
        select m.season, t.tier, avg(m.transfer_share) as avg_transfer_share
        from roster_mix m join tier t using (season, team_id) group by all
        union all
        select season, 'all D1', avg(transfer_share) from roster_mix group by all
    """).df()
    latest = shares[shares.season == shares.season.max()].sort_values("tier")
    power4 = (2, 7, 8, 23)  # ACC, Big Ten, Big 12, SEC
    p4 = ", ".join(map(str, power4))
    star_defs = {
        "leading scorer, 250+ points (main definition)": f"s.scoring_rank = 1 and s.points >= {STAR_MIN_POINTS}",
        "top-two scorer, 12+ points a game": "s.scoring_rank <= 2 and s.points / s.games >= 12",
        "any player, 15+ points and 20+ minutes a game": "s.points / s.games >= 15 and s.minutes / s.games >= 20",
    }
    exodus = {}
    for label, where in star_defs.items():
        for tiering, is_power in [("six power conferences", "{t}.tier = 'power'"),
                                  ("Power Four only", f"{{t}}.conf_id in ({p4})")]:
            d = con.execute(f"""
                select s.season + 1 as season, count(*) as stars,
                       round(100.0 * avg(coalesce(m.moved, false)::int), 1) as pct_moved,
                       round(100.0 * avg(coalesce(m.moved and {is_power.format(t='nt')}, false)::int), 1) as pct_moved_up
                from player_season s
                left join moves m on m.athlete_id = s.athlete_id and m.season = s.season + 1
                left join tier nt on nt.team_id = m.to_team and nt.season = m.season
                where {where} and not ({is_power.format(t='s')})
                  and s.season < (select max(season) from player_season)
                group by all order by season
            """).df()
            exodus[f"{label} | {tiering}"] = {int(r.season): {"stars": int(r.stars), "pct_moved": float(r.pct_moved),
                                                              "pct_moved_up": float(r.pct_moved_up)}
                                              for r in d.itertuples() if r.season in (2018, 2026)}
    games = con.execute("""
        select r.season, round(avg(r.games), 1) as games
        from team_results r join tier t using (season, team_id)
        where t.tier = 'mid' and r.season >= {first} group by all order by r.season
    """.format(first=FIRST_PLAYER_SEASON)).df()
    star_points = con.execute(f"""
        select count(*) as players, round(avg(from_points)) as mean_points, round(median(from_points)) as median_points
        from moves
        where moved and from_tier = 'mid' and to_tier = 'power' and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
          and season >= {ERA_START} and games_after >= 10
    """).df().iloc[0]
    return {
        "mid_major_games_per_team": {int(r.season): float(r.games) for r in games.itertuples()},
        "called_up_star_points_season_before": {k: int(v) for k, v in star_points.items()},
        "avg_transfer_share_latest": {r.tier: round(float(r.avg_transfer_share), 3) for r in latest.itertuples()},
        "star_exodus_by_definition": exodus,
    }


def transfer_push(con) -> dict:
    """How much do transfers move team ratings, and how much do cross-tier flows push the gap?

    For each team-season (2017-18 on), regress this season's rating on last season's
    rating plus the points (scored last season, at the old school) brought in from
    mid-majors, brought in from power teams, lost to mid-majors, lost to power teams
    and lost to players leaving D1. Fitted separately for power and mid-major teams,
    because a point scored at a mid-major is worth less at a power school.

    The push on the gap in a season is the average rating change that cross-tier
    transfers alone predict for power teams minus the same for mid-majors. It is the
    effect of that season's moves. The running total carries each tier's earlier pushes
    forward at that tier's own season-to-season carry-over (the coefficient on last
    season's rating), so it is what the model implies for the gap so far.
    """
    d = con.execute("""
        with f as (select season, from_team, to_team, from_tier, to_tier, from_points as p from moves where moved),
        sides as (
            select season, to_team as team_id, 'in' as dir, from_tier as other, p from f
            union all
            select season, from_team, 'out', to_tier, p from f),
        agg as (
            select season, team_id,
                   sum(p) filter (where dir = 'in' and other = 'mid') as in_mid,
                   sum(p) filter (where dir = 'in' and other = 'power') as in_power,
                   sum(p) filter (where dir = 'out' and other = 'mid') as out_mid,
                   sum(p) filter (where dir = 'out' and other = 'power') as out_power
            from sides group by all),
        gone as (
            select a.season + 1 as season, a.team_id, sum(a.points) as p
            from player_season a
            left join player_season b on b.athlete_id = a.athlete_id and b.season = a.season + 1
            where b.athlete_id is null and a.season < (select max(season) from player_season)
            group by all)
        select r1.season, r1.team_id, t.tier,
               r0.rating as r0, r1.rating as r1, r0.rating_capped as c0, r1.rating_capped as c1,
               coalesce(in_mid, 0) as in_mid, coalesce(in_power, 0) as in_power,
               coalesce(out_mid, 0) as out_mid, coalesce(out_power, 0) as out_power,
               coalesce(gone.p, 0) as gone
        from ratings r1
        join ratings r0 on r0.team_id = r1.team_id and r0.season = r1.season - 1
        join tier t on t.team_id = r1.team_id and t.season = r1.season
        left join agg on agg.season = r1.season and agg.team_id = r1.team_id
        left join gone on gone.season = r1.season and gone.team_id = r1.team_id
        where r1.season > {first}
    """.format(first=FIRST_PLAYER_SEASON)).df()
    flows = ["in_mid", "in_power", "out_mid", "out_power", "gone"]
    out = {"coefficients_per_100_points": {}, "push_on_gap_by_season": {}, "push_running_total": {}, "carry_over": {}}
    for before, after, label in [("r0", "r1", "uncapped"), ("c0", "c1", "capped")]:
        coefs, carry = {}, {}
        for tier in ["power", "mid"]:
            sub = d[d.tier == tier]
            c, se = ols(np.column_stack([sub[flows] / 100, sub[before]]), sub[after].values)
            coefs[tier] = {k: [round(float(c[i + 1]), 2), round(float(se[i + 1]), 2)] for i, k in enumerate(flows)}
            coefs[tier]["team_seasons"] = len(sub)
            carry[tier] = float(c[-1])
            # Cross-tier part only: power gains from mid imports and loses exports to mids; and vice versa.
            gain, loss = ("in_mid", "out_mid") if tier == "power" else ("in_power", "out_power")
            d.loc[sub.index, "push_" + label] = (c[flows.index(gain) + 1] * sub[gain] + c[flows.index(loss) + 1] * sub[loss]) / 100
        out["coefficients_per_100_points"][label] = coefs
        by = d.groupby(["season", "tier"])["push_" + label].mean().unstack()
        out["push_on_gap_by_season"][label] = {int(k): round(float(v), 2) for k, v in (by.power - by.mid).items()}
        out["push_power_side_" + label] = {int(k): round(float(v), 2) for k, v in by.power.items()}
        out["push_mid_side_" + label] = {int(k): round(float(-v), 2) for k, v in by.mid.items()}
        cum_p = cum_m = 0.0
        running = {}
        for season in sorted(by.index):
            cum_p = carry["power"] * cum_p + by.power[season]
            cum_m = carry["mid"] * cum_m + by.mid[season]
            running[int(season)] = round(cum_p - cum_m, 2)
        out["push_running_total"][label] = running
        out["carry_over"][label] = {k: round(v, 2) for k, v in carry.items()}
    return out


def trade_test(con, n_boot: int = 5000) -> dict:
    """Who wins the trade, both sides in the same unit (next-season margin).

    Mid-major side: adjusted change for teams whose star was kept minus teams
    whose star was called up (shared slope on last season's margin, as in
    paradox()). A called-up star played the next season, so she had a season
    left; "kept" is the natural counterfactual. Power side: importers vs
    non-importers, controlling for last season's margin. Teams are resampled
    with replacement (all of a team's seasons together, fixed seed) for 95%
    intervals.
    """
    fate = con.execute(f"""
        with fate as (
            select s.season, s.team_id,
                   case when m.athlete_id is null then 'left' when not m.moved then 'kept'
                        when m.to_tier = 'power' then 'up' else 'side' end as fate
            from player_season s
            left join moves m on m.athlete_id = s.athlete_id and m.season = s.season + 1
            where s.tier = 'mid' and s.scoring_rank = 1 and s.points >= {STAR_MIN_POINTS}
              and s.season between {ERA_START - 1} and (select max(season) - 1 from player_season))
        select fate.team_id, fate, r0.margin as mb, r1.margin as ma,
               coalesce(l.gone_nostar, 0) as gone, coalesce(l.lost_nostar, 0) as lost from fate
        join team_results r0 on r0.team_id = fate.team_id and r0.season = fate.season
        join team_results r1 on r1.team_id = fate.team_id and r1.season = fate.season + 1
        left join turnover l on l.team_id = fate.team_id and l.season = fate.season + 1
        order by fate.season, fate.team_id
    """).df()
    imp = con.execute(f"""
        with imports as (
            select season, to_team as team_id, count(*) as n from moves
            where moved and from_tier = 'mid' and to_tier = 'power'
              and from_rank = 1 and from_points >= {STAR_MIN_POINTS}
            group by all)
        select t.season, t.team_id, coalesce(i.n, 0) > 0 as imported, r0.margin as mb, r1.margin as ma,
               coalesce(l.gone, 0) as gone, coalesce(l.lost, 0) as lost
        from tier t
        left join imports i using (season, team_id)
        join team_results r1 on r1.team_id = t.team_id and r1.season = t.season
        join team_results r0 on r0.team_id = t.team_id and r0.season = t.season - 1
        left join turnover l on l.team_id = t.team_id and l.season = t.season
        where t.tier = 'power' and t.season >= {ERA_START}
        order by t.season, t.team_id
    """).df()
    groups = ["kept", "up", "side", "left"]

    def loss(df: pd.DataFrame, ctl: list[str]) -> float:
        D = np.column_stack([(df.fate == g).astype(float) for g in groups])
        X = np.column_stack([D, df.mb - df.mb.mean()] + [df[c] - df[c].mean() for c in ctl])
        c = np.linalg.lstsq(X, (df.ma - df.mb).values, rcond=None)[0]
        return float(c[0] - c[1])

    def gain(df: pd.DataFrame, ctl: list[str]) -> float:
        X = np.column_stack([np.ones(len(df)), df.imported.astype(float), df.mb] + [df[c] for c in ctl])
        return float(np.linalg.lstsq(X, df.ma.values, rcond=None)[0][1])

    # Resample whole teams (each team appears in up to five seasons).
    def by_team(df: pd.DataFrame):
        teams = df.team_id.unique()
        rows = {t: np.flatnonzero(df.team_id.values == t) for t in teams}
        return teams, rows

    ft, fr = by_team(fate)
    it, ir = by_team(imp)
    ci = lambda a: [round(float(v), 2) for v in np.percentile(a, [2.5, 97.5])]

    def spec(ctl: list[str]) -> dict:
        rng = np.random.default_rng(2026)
        ls, gs = [], []
        for _ in range(n_boot):
            ls.append(loss(fate.iloc[np.concatenate([fr[t] for t in rng.choice(ft, len(ft))])], ctl))
            gs.append(gain(imp.iloc[np.concatenate([ir[t] for t in rng.choice(it, len(it))])], ctl))
        ls, gs = np.array(ls), np.array(gs)
        l0, g0 = loss(fate, ctl), gain(imp, ctl)
        return {
            "mid_major_loss_vs_keeping": round(l0, 2), "mid_major_loss_ci95": ci(ls),
            "power_gain_from_import": round(g0, 2), "power_gain_ci95": ci(gs),
            "loss_minus_gain": round(l0 - g0, 2), "loss_minus_gain_ci95": ci(ls - gs),
            "share_of_resamples_loss_over_gain": round(float(np.mean(ls > gs)), 3),
            "share_of_resamples_loss_over_twice_gain": round(float(np.mean(ls > 2 * gs)), 3),
        }

    base = spec([])
    return {
        "mid_major_teams": len(fate), "called_up_teams": int((fate.fate == "up").sum()),
        "kept_teams": int((fate.fate == "kept").sum()),
        "power_team_seasons": len(imp), "importer_team_seasons": int(imp.imported.sum()),
        # Unadjusted (last season's margin only), kept for comparison.
        **base,
        # Headline: same control on both sides for the share of last season's
        # minutes lost to players who left D1 (mostly graduations, settled before
        # any import, so the import can't have caused them).
        "adjusted_for_players_leaving_d1": spec(["gone"]),
        # Stricter check: also adjusts for teammates who transferred out; some may
        # have left because a star was arriving, so this may over-adjust.
        "adjusted_for_all_departures": spec(["lost"]),
        "importer_minutes_lost_share": round(float(imp[imp.imported].lost.mean()), 3),
        "non_importer_minutes_lost_share": round(float(imp[~imp.imported].lost.mean()), 3),
        "importer_minutes_left_d1_share": round(float(imp[imp.imported].gone.mean()), 3),
        "non_importer_minutes_left_d1_share": round(float(imp[~imp.imported].gone.mean()), 3),
        "bootstrap_resamples": n_boot,
    }


def called_up_eligibility(con) -> dict:
    """How much eligibility called-up stars had left (proxy from seasons played).

    No class years in the data, so: seasons a player appeared in D1 before the
    move, against 4 seasons plus the COVID-19 extra year for anyone who played
    in 2020-21. Players first seen in 2016-17 may have earlier seasons, so they
    are left out. Redshirt and junior-college years are not visible.
    """
    df = con.execute(f"""
        with up as (
            select athlete_id, season from moves
            where moved and from_tier = 'mid' and to_tier = 'power'
              and from_rank = 1 and from_points >= {STAR_MIN_POINTS} and season >= {ERA_START})
        select u.athlete_id, u.season,
               count(*) filter (where p.season < u.season) as prior,
               min(p.season) as first_seen,
               bool_or(p.season = 2021) as played_2021,
               count(*) filter (where p.season > u.season) as seasons_after
        from up u join player_season p on p.athlete_id = u.athlete_id
        group by all
    """).df()
    known = df[df.first_seen > FIRST_PLAYER_SEASON].copy()
    known["left_after"] = 4 + known.played_2021.astype(int) - known.prior - 1
    final = known.left_after <= 0
    check = known[known.season < known.season.max()]
    more = check.left_after >= 1
    return {
        "called_up_stars": len(df), "with_full_history": len(known),
        "pct_likely_final_season": round(100 * float(final.mean()), 1),
        "pct_with_season_left": round(100 * float((~final).mean()), 1),
        "prior_seasons": {int(k): int(v) for k, v in known.prior.value_counts().sort_index().items()},
        "check_with_season_left_played_again": [int((more & (check.seasons_after > 0)).sum()), int(more.sum())],
        "check_final_season_played_again": [int((~more & (check.seasons_after > 0)).sum()), int((~more).sum())],
    }


def portal_expectations(con) -> tuple[pd.DataFrame, dict]:
    """Every transfer into a power program since 2021-22, split as in Purdue's
    scorecard, for Purdue, the rest of the Big Ten and all power programs; plus
    a simple projection of first-season scoring from scoring the season before.

    Groups: from a mid-major with 15+ points a game; from a mid-major under 15;
    from another power program. The projection is a straight line per origin
    tier, fitted on transfers who played at least 10 games, with the 10th and
    90th percentiles of the residuals as a range.
    """
    imp = con.execute(f"""
        select m.season, m.to_team, m.from_tier, m.ppg_before, m.ppg_after, m.mpg_after,
               m.games_after, t.conf_id as to_conf
        from moves m join tier t on t.team_id = m.to_team and t.season = m.season
        where m.moved and m.to_tier = 'power' and m.season >= {ERA_START}
    """).df()
    imp["group"] = np.where(imp.from_tier == "power", "from a power program",
                            np.where(imp.ppg_before >= 15, "mid-major, 15+ points", "mid-major, under 15"))
    sets = [("Purdue", imp.to_team == PURDUE),
            ("Rest of the Big Ten", (imp.to_conf == BIG_TEN) & (imp.to_team != PURDUE)),
            ("All power programs", pd.Series(True, index=imp.index))]
    rows = []
    for label, mask in sets:
        for g, d in imp[mask].groupby("group"):
            rows.append({"set": label, "group": g, "players": len(d),
                         "ppg_before": round(d.ppg_before.mean(), 1), "ppg_after": round(d.ppg_after.mean(), 1),
                         "pct_kept": round(100 * d.ppg_after.mean() / d.ppg_before.mean(), 0),
                         "pct_20_min": round(100 * (d.mpg_after >= 20).mean(), 0),
                         "pct_scored_more": round(100 * (d.ppg_after > d.ppg_before).mean(), 0)})
    scorecard = pd.DataFrame(rows).sort_values(["set", "group"]).reset_index(drop=True)

    model = {}
    fit = imp[imp.games_after >= 10]
    for tier, d in fit.groupby("from_tier"):
        X = np.column_stack([np.ones(len(d)), d.ppg_before])
        c = np.linalg.lstsq(X, d.ppg_after.values, rcond=None)[0]
        resid = d.ppg_after.values - X @ c
        model[tier] = {"players": len(d), "intercept": round(float(c[0]), 2), "slope": round(float(c[1]), 3),
                       "resid_p10": round(float(np.percentile(resid, 10)), 2),
                       "resid_p90": round(float(np.percentile(resid, 90)), 2),
                       "r2": round(float(1 - resid.var() / d.ppg_after.var()), 2),
                       "max_ppg_before": round(float(d.ppg_before.max()), 1)}
    # Mid-major scoring that projects the same as a 10-point power transfer.
    p, m = model["power"], model["mid"]
    model["mid_equivalent_of_10ppg_power_transfer"] = round(
        (p["intercept"] + 10 * p["slope"] - m["intercept"]) / m["slope"], 1)
    return scorecard, model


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
    con.register("ratings_df", ratings)
    con.execute("create or replace table ratings as select * from ratings_df")
    tables["team_ratings"] = ratings
    tables["ncaa_tournament"] = ncaa_tournament(con)
    tables["tournament_expected"] = tournament_expected(con)
    tables["talent_exchange"] = talent_exchange(con)
    tables["mover_stage"] = mover_stage(con)
    tables["gap_by_season"] = gap_by_season(ratings)
    tables.update(purdue(con))
    tables["portal_scorecard"], portal_model = portal_expectations(con)
    tables["conferences"] = con.execute("""
        select distinct conference_id as conf_id, conference_short_name as conference
        from teams order by conf_id
    """).df()

    for name, df in tables.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(df)} rows")

    findings = paradox(con)
    findings["robustness"] = robustness(con, ratings)
    findings["transfer_push"] = transfer_push(con)
    findings["page_checks"] = page_checks(con)
    findings["trade_test"] = trade_test(con)
    findings["called_up_eligibility"] = called_up_eligibility(con)
    findings["portal_model"] = portal_model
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
