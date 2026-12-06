r"""Predict one fixture with all three frozen tiers.

Usage:
  python src\predict_match.py --home Arsenal --away Chelsea --models results_test/frozen_models.pkl --matches data\reddit_comments_match_data.csv --reddit data\reddit_comments.csv --nli-cache results/tier3_comment_scores.csv --teams teams.json
  
  List the valid team names:  python src\predict_match.py --list-teams --teams data/teams.json

Output:
  Input: home team Arsenal, away team Chelsea
  Configuration                              Home   Draw   Away
  Tier 1: statistics only                     55%    25%    20%
  Tier 2: statistics + VADER                  65%    20%    15%
  Tier 3: statistics + DistilRoBERTa NLI      70%    18%    12%

The models are the ones saved by run_test.py. This script never reads or changes the
test evaluation, so it can be run as often as you like.

If the fixture is in the match table, its Elo, form and pre-kickoff Reddit text are used.
Otherwise each team's latest known Elo/form is used and the text features are set to
the training average (i.e. the text tiers add no information).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

import baseline
import run_test as rt
import tier3 as t3

FALLBACK_ALIASES = {"man utd": "Man United", "forest": "Nott'm Forest", "nottm forest": "Nott'm Forest",
                    "spurs": "Tottenham", "wolverhampton": "Wolves"}


def load_aliases(teams_json):
    """Alias -> canonical team name, from teams.json (keys are the names used in the match table).
    An alias shared by two clubs is ambiguous and dropped."""
    seen, out = {}, {}
    if teams_json and os.path.exists(teams_json):
        for team, cfg in json.load(open(teams_json))["teams"].items():
            for a in [team] + cfg.get("aliases", []):
                seen.setdefault(a.strip().lower(), set()).add(team)
        out = {a: next(iter(t)) for a, t in seen.items() if len(t) == 1}
    return {**FALLBACK_ALIASES, **out}


def resolve(name, teams, aliases):
    key = name.strip().lower()
    by_lower = {t.lower(): t for t in teams}
    if key in by_lower:
        return by_lower[key]
    if aliases.get(key) in teams:
        return aliases[key]
    sys.exit(f"Unknown team '{name}'. Known teams: {', '.join(sorted(teams))}")


def latest_stats(d, team):
    """Most recent Elo and Form5 for a team, from its last match (as home or away)."""
    m = d[(d.HomeTeam == team) | (d.AwayTeam == team)].iloc[-1]
    home = m.HomeTeam == team
    return (m.HomeElo if home else m.AwayElo), (m.Form5Home if home else m.Form5Away), m.MatchDate


def pct(p):
    """Round to whole percents that sum to exactly 100 (largest remainder)."""
    raw = np.asarray(p) * 100
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[: 100 - out.sum()]:
        out[i] += 1
    return out


def main(home, away, models_path, matches_csv, reddit_csv, date=None, nli_cache=None, teams_json=None):
    with open(models_path, "rb") as f:
        bundle = pickle.load(f)
    d, comments, _ = rt.build_table(matches_csv, reddit_csv)
    teams = set(d.HomeTeam) | set(d.AwayTeam)
    aliases = load_aliases(teams_json)
    home, away = resolve(home, teams, aliases), resolve(away, teams, aliases)
    if home == away:
        sys.exit("Home and away team must differ.")

    fx = d[(d.HomeTeam == home) & (d.AwayTeam == away)]
    if date:
        fx = fx[fx.MatchDate == pd.Timestamp(date)]
    note, actual, score = [], None, ""
    if len(fx):
        row = fx.iloc[[-1]].copy()                      # latest matching fixture
        b1 = baseline.snap(d, rt.CONFIG["split_rows"][0])
        b2 = baseline.snap(d, rt.CONFIG["split_rows"][1])
        pos = int(row.index[0])                         # d has a 0..n-1 index in date order
        split = "train" if pos < b1 else "dev" if pos < b2 else "test"
        actual = row.FTResult.iloc[0] if pd.notna(row.FTResult.iloc[0]) else None
        try:                                            # score, if the match table has the goal columns
            g = pd.read_csv(matches_csv, usecols=["MatchID", "FTHome", "FTAway"]).set_index("MatchID")
            gh, ga = g.loc[row.match_id.iloc[0]]
            score = f", score {int(gh)}-{int(ga)}" if pd.notna(gh) and pd.notna(ga) else ""
        except (ValueError, KeyError):
            score = ""
        if split != "test":
            note.append(f"This match is in the {split} split: the final models were fitted on it, so these "
                        f"probabilities are in-sample and look better than they would for an unseen match.")
        note.append(f"Fixture found in data ({row.MatchDate.iloc[0].date()}): "
                    f"using its Elo, form and pre-kickoff Reddit text "
                    f"({int(row.n_comments.iloc[0])} comments).")
        if row.n_comments.iloc[0] > 0:
            row = rt.add_nli(row.reset_index(drop=True), comments, set(row.match_id), nli_cache or "nli_cache.csv")
        if row.n_comments.iloc[0] < bundle["config"]["m"]:
            note.append(f"Fewer than m={bundle['config']['m']} comments: text-based tiers are unreliable here.")
    else:
        he, hf, hd = latest_stats(d, home)
        ae, af, ad = latest_stats(d, away)
        row = pd.DataFrame([{"HomeElo": he, "AwayElo": ae, "Form5Home": hf, "Form5Away": af,
                             "EloDiff": he - ae, "Form5Diff": hf - af}])
        note.append(f"Fixture not in data: using each team's latest known Elo/form "
                    f"({home} as of {hd.date()}, {away} as of {ad.date()}; these are pre-match values of "
                    f"their last games, so slightly stale). No Reddit text: Tier 2/3 text features set to the "
                    f"training average.")

    lines = []
    for name in ["Tier 1", "Tier 2", "Tier 3"]:
        sc, model, feats = bundle["fitted"][name]
        x = row.reindex(columns=feats).astype(float)
        for i, c in enumerate(feats):                    # missing text feature -> training mean = neutral
            x[c] = x[c].fillna(sc.mean_[i])
        p = rt.predict_proba(sc, model, x, feats)[0]
        h, dr, a = pct(p)
        lines.append((f"{name}: {bundle['conditions'][name][0]}", h, dr, a))

    print(f"Input: home team {home}, away team {away}")
    w = max(len(l[0]) for l in lines) + 2
    print(f"{'Configuration':<{w}}{'Home':>6}{'Draw':>7}{'Away':>7}")
    for label, h, dr, a in lines:
        print(f"{label:<{w}}{h:>5}%{dr:>6}%{a:>6}%")
    if actual in ("H", "D", "A"):
        words = {"H": f"Home win ({home})", "D": "Draw", "A": f"Away win ({away})"}[actual]
        print(f"{'Actual result':<{w}}{words}{score}")
    elif len(fx):
        print(f"{'Actual result':<{w}}(not recorded / not played yet)")
    else:
        print(f"{'Actual result':<{w}}(fixture not in data)")
    for n in note:
        print(f"note: {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home")
    ap.add_argument("--away")
    ap.add_argument("--models", default="results_test/frozen_models.pkl")
    ap.add_argument("--matches")
    ap.add_argument("--reddit")
    ap.add_argument("--date", default=None, help="YYYY-MM-DD, to pick a specific fixture")
    ap.add_argument("--nli-cache", default=None)
    ap.add_argument("--teams", default=None, help="teams.json, used for team-name aliases (Spurs, MUFC, ...)")
    ap.add_argument("--list-teams", action="store_true",
                    help="print one name per team (from --teams or --matches) and exit")
    a = ap.parse_args()
    if a.list_teams:
        if a.teams and os.path.exists(a.teams):
            names = list(json.load(open(a.teams))["teams"])
        elif a.matches:
            m = pd.read_csv(a.matches, usecols=["HomeTeam", "AwayTeam"])
            names = sorted(set(m.HomeTeam) | set(m.AwayTeam))
        else:
            ap.error("--list-teams needs --teams teams.json or --matches <csv>")
        print("\n".join(sorted(names)))
        sys.exit(0)
    missing = [f"--{k}" for k in ("home", "away", "matches", "reddit") if not getattr(a, k)]
    if missing:
        ap.error("required: " + ", ".join(missing))
    main(a.home, a.away, a.models, a.matches, a.reddit, a.date, a.nli_cache, a.teams)
