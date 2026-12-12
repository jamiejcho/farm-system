"""Bundle the tables in data/ into site/data.js for the web page.

Run after build_data.py:
    .venv/bin/python analysis/export_site_data.py

The page reads window.FARM_DATA, so it works from file:// as well as when hosted.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SITE = ROOT / "site"
ERA_START = 2022


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    read = lambda name: pd.read_csv(DATA / f"{name}.csv")
    findings = json.loads((DATA / "findings.json").read_text())

    exodus = read("star_exodus")
    exodus["stayed"] = exodus.returned - exodus.moved
    exodus["moved_mid"] = exodus.moved - exodus.moved_up

    ratings = read("team_ratings")
    ratings = ratings[ratings.season >= 2017][["season", "team", "tier", "rating", "rating_capped"]]

    movers = read("star_movers")
    movers = movers[(movers.season >= ERA_START) & (movers.games_after >= 10)]
    conf = dict(read("conferences")[["conf_id", "conference"]].values)
    movers["from_conf"] = movers.from_conf.map(conf)
    movers["to_conf"] = movers.to_conf.map(conf)

    big_ten = read("big_ten_roster_mix")
    big_ten = big_ten[big_ten.season == big_ten.season.max()]

    payload = {
        "exodus": records(exodus),
        "gap": records(read("gap_by_season")),
        "ratings": records(ratings),
        "movers": records(movers.drop(columns=["to_color"])),
        "outcomes": records(read("player_outcomes")),
        "fallout": findings["mid_major_fallout"],
        "importers": findings["power_importers"],
        "reverse": findings["transfer_share_vs_winning"],
        "tournament": records(read("ncaa_tournament").fillna("")),
        "tourney_expected": records(read("tournament_expected")),
        "exchange": records(read("talent_exchange")),
        "stage": records(read("mover_stage")),
        "robust": findings["robustness"],
        "adjusted": findings["adjusted_change_by_group"],
        "push": findings["transfer_push"],
        "checks": findings["page_checks"],
        "trade": findings["trade_test"],
        "elig": findings["called_up_eligibility"],
        "portal": records(read("portal_scorecard")),
        "portalModel": findings["portal_model"],
        "purdue": records(read("purdue_seasons").query("season >= 2017")),
        "purdueTransfers": records(read("purdue_transfers")),
        "bigTen": records(big_ten),
    }
    SITE.mkdir(exist_ok=True)
    out = SITE / "data.js"
    out.write_text("window.FARM_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
