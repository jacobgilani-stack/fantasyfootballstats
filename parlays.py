"""
Suggested parlays: four a week (safe, medium, high, insane), saved before kickoff and graded afterwards.

The saved picks live in site/parlays.json. The GitHub workflow commits that file after each run, which is
what makes the track record real: once a week's picks are saved, they are never changed, only graded.
"""
import datetime as dt
import json
import math
import os
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
STAKE = 10.0            # pretend dollars on every parlay
MIN_GAMES = 7           # wait until at least this many upcoming games have betting lines
VOID_AFTER_DAYS = 10    # a game still unplayed this long after its date counts as void

# Same model as the page's Game picks tab. Keep these in step with index.html.
HFA, MARGIN_SD, VEGAS_WEIGHT = 1.8, 13.5, 0.7
# Spread and total bets are counted as 50-50. Tested on every game since 2015, the model's opinion
# against the betting line did no better than a coin flip, so claiming an edge would be misleading.

TIERS = ["safe", "medium", "high", "insane"]


def cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def dec(american):
    a = float(american)
    return 1 + (a / 100 if a > 0 else 100 / -a)


def num(v):
    return None if v is None or pd.isna(v) else float(v)


def season_games(sched_raw, season):
    s = sched_raw[(sched_raw["season"] == season) & (sched_raw["game_type"] == "REG")]
    out = []
    for r in s.to_dict("records"):
        out.append({"wk": int(r["week"]), "home": r["home_team"], "away": r["away_team"],
                    "hs": num(r.get("home_score")), "as": num(r.get("away_score")),
                    "day": str(r.get("gameday")), "time": str(r.get("gametime")),
                    "spread": num(r.get("spread_line")), "total": num(r.get("total_line")),
                    "home_ml": num(r.get("home_moneyline")), "away_ml": num(r.get("away_moneyline")),
                    "home_sp": num(r.get("home_spread_odds")), "away_sp": num(r.get("away_spread_odds")),
                    "over": num(r.get("over_odds")), "under": num(r.get("under_odds"))})
    return out


def is_final(g):
    return g["hs"] is not None and g["as"] is not None


def kickoff(g):
    try:
        return dt.datetime.strptime(f"{g['day']} {g['time']}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    except ValueError:
        try:
            return dt.datetime.strptime(g["day"], "%Y-%m-%d").replace(tzinfo=ET)
        except ValueError:
            return None


def ratings(games, prev, before_wk):
    """Points scored and allowed per team, recent games counting more, leaning on last season early."""
    done = [g for g in games if g["wk"] < before_wk and is_final(g)]
    prev = [g for g in prev if is_final(g)]
    pool = done or prev
    L = sum(g["hs"] + g["as"] for g in pool) / (2 * len(pool)) if pool else 22.0
    prior, acc = {}, {}
    for g in prev:
        for t, f, a in ((g["home"], g["hs"], g["as"]), (g["away"], g["as"], g["hs"])):
            o = prior.setdefault(t, [0, 0, 0]); o[0] += f; o[1] += a; o[2] += 1
    for g in done:
        w = 0.92 ** (before_wk - 1 - g["wk"])
        for t, f, a in ((g["home"], g["hs"], g["as"]), (g["away"], g["as"], g["hs"])):
            o = acc.setdefault(t, [0, 0, 0]); o[0] += w * f; o[1] += w * a; o[2] += w
    off, dfn, K = {}, {}, 3
    for t in {x for g in games for x in (g["home"], g["away"])}:
        p = prior.get(t)
        po = L + (p[0] / p[2] - L) * 2 / 3 if p else L
        pa = L + (p[1] / p[2] - L) * 2 / 3 if p else L
        o = acc.get(t, [0, 0, 0])
        off[t] = (o[0] + K * po) / (o[2] + K)
        dfn[t] = (o[1] + K * pa) / (o[2] + K)
    return off, dfn, L


def legs_for(g, R):
    """Every bet we could make on one game, with the model's chance of it winning."""
    off, dfn, L = R
    if None in (g["spread"], g["total"], g["home_ml"], g["away_ml"]):
        return []
    hs = off[g["home"]] + dfn[g["away"]] - L + HFA / 2
    as_ = off[g["away"]] + dfn[g["home"]] - L - HFA / 2
    margin = VEGAS_WEIGHT * g["spread"] + (1 - VEGAS_WEIGHT) * (hs - as_)
    ph = cdf(margin / MARGIN_SD)
    # Which way the model leans (in points): only used to choose between equally priced bets
    side, tot = hs - as_ - g["spread"], hs + as_ - g["total"]
    raw = [("ml", g["home"], None, g["home_ml"], ph, 0), ("ml", g["away"], None, g["away_ml"], 1 - ph, 0),
           ("spread", g["home"], -g["spread"], g["home_sp"], 0.5, side), ("spread", g["away"], g["spread"], g["away_sp"], 0.5, -side),
           ("total", "over", g["total"], g["over"], 0.5, tot), ("total", "under", g["total"], g["under"], 0.5, -tot)]
    return [{"type": t, "home": g["home"], "away": g["away"], "day": g["day"], "pick": pick, "line": line,
             "odds": int(o), "p": round(p, 4), "lean": round(lean, 1), "res": None}
            for t, pick, line, o, p, lean in raw if o is not None and abs(o) >= 100]


def choose(legs, n, key, used=()):
    """The n best legs by key, never two from the same game (those outcomes are linked)."""
    games, out = {(l["home"], l["away"]) for l in used}, []
    for l in sorted(legs, key=key, reverse=True):
        gm = (l["home"], l["away"])
        if gm not in games:
            games.add(gm); out.append(dict(l))
            if len(out) == n:
                return out
    return None


def build_week(games, R):
    legs = [l for g in games for l in legs_for(g, R)]
    ml = [l for l in legs if l["type"] == "ml"]
    pts = [l for l in legs if l["type"] != "ml"]
    value = lambda l: (l["p"] * dec(l["odds"]), l["lean"])
    # Prices shorter than -700 add risk but almost no payout
    fav = [l for l in ml if l["odds"] >= -700]
    out = {"safe": choose(fav, 2, lambda l: l["p"]),
           "medium": choose([l for l in ml if 0.56 <= l["p"] <= 0.74], 3, value)
                     or choose([l for l in fav if l["p"] >= 0.5], 3, value),
           "high": choose(pts, 4, value)}
    dogs = choose([l for l in ml if l["odds"] >= 120 and l["p"] >= 0.25], 2, value)
    rest = choose(pts, 3, value, dogs) if dogs else None
    out["insane"] = dogs + rest if rest else None
    return out


def summarize(b):
    """Fill in a parlay's odds, chance, status and result from its legs."""
    b["p"] = round(math.prod(l["p"] for l in b["legs"]), 5)
    b["dec"] = round(math.prod(dec(l["odds"]) for l in b["legs"]), 3)
    res = [l["res"] for l in b["legs"]]
    if "L" in res:
        b["status"], b["net"] = "lost", -STAKE
    elif None in res:
        b["status"], b["net"] = "open", 0
    else:   # pushed or void legs drop out, like at a sportsbook
        won = [dec(l["odds"]) for l in b["legs"] if l["res"] == "W"]
        b["status"] = "won" if won else "push"
        b["net"] = round(STAKE * (math.prod(won) - 1), 2) if won else 0
    return b


def grade_leg(l, g, today):
    if g is None:
        return "V"
    if not is_final(g):
        try:
            late = (today - dt.date.fromisoformat(g["day"])).days > VOID_AFTER_DAYS
        except ValueError:
            late = False
        return "V" if late else None
    m, t = g["hs"] - g["as"], g["hs"] + g["as"]
    if l["type"] == "total":
        d = t - l["line"] if l["pick"] == "over" else l["line"] - t
    else:
        d = (m if l["pick"] == g["home"] else -m) + (l["line"] or 0)
    return "W" if d > 0 else "L" if d < 0 else "P"


def grade(b, games, today):
    idx = {(g["wk"], g["home"], g["away"]): g for g in games}
    for l in b["legs"]:
        if l["res"] is None:
            g = idx.get((b["week"], l["home"], l["away"]))
            l["res"] = grade_leg(l, g, today)
            if g and is_final(g):
                l["score"] = [int(g["as"]), int(g["hs"])]
    return summarize(b)


def make(season, week, games, R, made=None):
    return [summarize({"season": season, "week": week, "tier": t, "made": made, "legs": legs})
            for t, legs in build_week(games, R).items() if legs]


def backtest(sched_raw, season, weeks, today):
    games, prev = season_games(sched_raw, season), season_games(sched_raw, season - 1)
    out = []
    for w in weeks:
        wk = [g for g in games if g["wk"] == w]
        out += [grade(b, games, today) for b in make(season, w, wk, ratings(games, prev, w))]
    return out


def update(sched_raw, season, next_week, last_done, path, now=None):
    now = now or dt.datetime.now(ET)
    saved = []
    if os.path.exists(path):
        with open(path) as f:      # a damaged file raises here, so saved picks are never overwritten
            saved = json.load(f)["live"]
    games, prev = season_games(sched_raw, season), season_games(sched_raw, season - 1)
    for b in saved:
        if b["status"] == "open" or any(l["res"] is None for l in b["legs"]):
            grade(b, games if b["season"] == season else season_games(sched_raw, b["season"]), now.date())
    have = {(b["season"], b["week"]) for b in saved}
    if next_week and (season, next_week) not in have:
        soon = now + dt.timedelta(minutes=30)
        ahead = [g for g in games if g["wk"] == next_week and not is_final(g) and kickoff(g) and kickoff(g) > soon]
        lined = [g for g in ahead if None not in (g["spread"], g["total"], g["home_ml"], g["away_ml"])]
        if len(lined) >= MIN_GAMES:
            saved += make(season, next_week, lined, ratings(games, prev, next_week),
                          now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"))
            print(f"  saved week {next_week} parlays")
        else:
            print(f"  week {next_week} parlays not made: {len(lined)} upcoming games have lines, need {MIN_GAMES}")
    have = {(b["season"], b["week"]) for b in saved}
    weeks = [w for w in range(2, (last_done or 0) + 1) if (season, w) not in have]
    data = {"stake": STAKE, "live": saved, "backtest": backtest(sched_raw, season, weeks, now.date())}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, path)
    return data
