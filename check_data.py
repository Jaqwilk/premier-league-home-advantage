"""Optional independent check. Run from the repository root with internet access."""
import json
from urllib.request import urlopen

from tools import load_data

# Match the second archive's club names to Football-Data names.
NAMES = {
    "Nottingham Forest": "Nott'm Forest", "Leeds United": "Leeds",
    "West Ham United": "West Ham", "Newcastle United": "Newcastle",
    "Leicester City": "Leicester", "Norwich City": "Norwich",
    "Brighton & Hove Albion": "Brighton", "West Bromwich Albion": "West Brom",
    "Wolverhampton Wanderers": "Wolves", "Tottenham Hotspur": "Tottenham",
    "Ipswich Town": "Ipswich", "Luton Town": "Luton",
}


def club(name):
    name = name.removesuffix(" FC").removeprefix("AFC ").removesuffix(" AFC")
    name = name.replace("Manchester", "Man")
    return NAMES.get(name, name)


for season, games in load_data().groupby("Season"):
    year = season.replace("/", "-")
    url = f"https://raw.githubusercontent.com/openfootball/football.json/master/{year}/en.1.json"
    with urlopen(url, timeout=30) as response:
        matches = json.load(response)["matches"]
    reference = {(club(m["team1"]), club(m["team2"])): m for m in matches}
    assert len(reference) == len(matches) == len(games)
    for game in games.itertuples():
        match = reference[game.HomeTeam, game.AwayTeam]
        score = match["score"]
        if isinstance(score, dict):
            score = score["ft"]
        assert score == [game.FTHG, game.FTAG], match
        assert match["date"] == str(game.Date.date()), match
    print(season, len(games), "fixtures, dates and scores match OpenFootball")
