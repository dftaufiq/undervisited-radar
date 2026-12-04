"""Undervisited Radar: rank the next Roblox breakout.

Reads each snapshot at /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: the eligible games (visits < 25,000) most likely to
reach 100,000 visits within 30 days, likeliest first, at most 10.

Method: two regressions over 20 per-game features, both fitted
offline on the bounty's 12 practice snapshots (2,325 eligible games,
68 breakouts) on standardized features, with the fitted constants
baked in below: a logistic regression P(breakout) (IRLS, L2 = 1.0)
and a ridge regression (l2 = 10.0) predicting log10(end-of-30-days
visits + 1). Games are ranked by a fractional-rank blend of the two
(0.75 logistic, 0.25 ridge). The features mix visit levels, growth
slopes and momentum, favorites/session staying-power signals (and
their interaction), cap proximity, a geometric projection and the
platform drift. A platform-drift rule detects weeks where nothing
breaks out, and the list length adapts to the expected number of
breakouts.

Self-contained, standard library only, fully deterministic.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"
ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10
DRIFT_MAX = 0.875  # established-game drift at or below this: dead week

# Fitted on the 12 practice snapshots (standardization + logistic).
# Feature set revised during development: the last-day and last-7-day
# level features were dropped and cap proximity plus the
# session x favorites-rate interaction were added (see game_features);
# both models were refitted on the revised set.
MU = [3.50054, 2.04649, 1.0811, 0.0536467, 0.0778028, 0.0388587,
      0.61675, 0.0524672, 2.15799, 13.8987, 1.55164, 2.80075, 0.142304,
      4.6673, 1.1169, 0.852258, 0.0389441, 0.279427, 0.246005, 0.867821]
SD = [0.571093, 0.671468, 1.93133, 0.0887347, 0.180119, 0.125679,
      1.85641, 0.029847, 0.614314, 7.74814, 0.686942, 2.47043, 0.178069,
      1.26709, 0.290247, 0.287697, 0.233458, 0.256407, 0.255202, 0.8429]
LOGI_W = [0.156623, 1.03146, 0.922564, -0.701135, 0.23075, 0.756919,
          -0.433073, 0.352008, 1.14926, 0.584285, -0.982767, -0.73148,
          1.3397, 1.46355, 0.623268, -1.00121, -0.229449, -2.77821,
          -0.645862, -0.424005, -6.17786]  # last entry: intercept

# Ridge regression on the same (revised) features and standardization,
# fitted on the same 12 practice snapshots with l2 = 10.0, predicting
# log10(visits at the end of the 30 days + 1).
RIDGE_W = [0.254547, 0.208987, 0.274404, -0.22906, -0.00955872,
           0.13127, -0.0508482, -0.00319785, 0.087995, 0.0253125,
           -0.0133645, -0.0979151, 0.198217, 0.216221, 0.0390485,
           -0.175409, -0.0780425, -0.333695, -0.0352878, -0.00780312,
           3.9303]  # last entry: intercept

# Ranking blend: fractional rank of P(breakout) vs of the ridge
# prediction (see rank_snapshot).
BLEND_LOGI = 0.75
BLEND_RIDGE = 0.25


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _slope(xs):
    """Least-squares slope of xs against 0..n-1."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = _mean(xs)
    num = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def platform_drift(games):
    """Established games (visits >= 25,000): last-day visits summed
    over first-day visits summed. 1.0 when there are none."""
    first = 0
    last = 0
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX_VISITS:
            d = g.get("daily_visits") or [0]
            first += d[0]
            last += d[-1]
    if first <= 0:
        return 1.0
    return last / first


def game_features(g, drift):
    """The 20 raw features for one game."""
    d = [float(x) for x in (g.get("daily_visits") or [0])]
    if not d:
        d = [0.0]
    visits = float(g.get("visits", 0))
    favorites = float(g.get("favorites", 0))
    session = float(g.get("avg_session_min", 0.0))
    age = float(g.get("days_since_release", 1))

    lg = [math.log10(x + 1.0) for x in d]
    half = max(1, len(d) // 2)
    first_half = d[:half]
    second_half = d[half:] or d[-1:]
    last3 = d[-3:]
    prev3 = d[-6:-3] or d[:3]

    slope_all = _slope(lg)
    slope_recent = _slope(lg[-7:])
    slope_first = _slope(lg[:7])

    # Geometric 30-day projection from the recent level and the trend.
    base = _mean(last3)
    growth = 10.0 ** slope_all
    growth = min(1.30, max(0.80, growth))
    proj = 0.0
    level = base
    for _ in range(30):
        level *= growth
        proj += level

    total_daily = sum(d)
    diffs = [lg[i + 1] - lg[i] for i in range(len(lg) - 1)]
    if diffs:
        md = _mean(diffs)
        vol = math.sqrt(_mean([(x - md) ** 2 for x in diffs]))
    else:
        vol = 0.0

    return [
        math.log10(visits + 1.0),                    # 0 log visits
        math.log10(_mean(last3) + 1.0),              # 1 last-3 mean (log)
        math.log((_mean(second_half) + 1.0) /
                 (_mean(first_half) + 1.0)),          # 2 half momentum
        slope_all,                                   # 3 log slope, all
        slope_recent,                                # 4 log slope, last 7
        slope_first,                                 # 5 log slope, first 7
        math.log((d[-1] + 1.0) / (_mean(prev3) + 1.0)),  # 6 last-day jump
        favorites / max(visits, 1.0),                # 7 favorites rate
        math.log10(favorites + 1.0),                 # 8 log favorites
        session,                                     # 9 session minutes
        math.log10(max(age, 1.0)),                   # 10 log age (days)
        max(d) / (_mean(d) + 1.0),                   # 11 spike ratio
        d[-1] / (total_daily + 1.0),                 # 12 last-day share
        math.log10(visits + proj + 1.0),             # 13 projected total
        drift,                                       # 14 platform drift
        sum(1 for x in d if x > 0) / len(d),          # 15 active-day share
        slope_recent - slope_first,                  # 16 acceleration
        vol,                                         # 17 log-diff volatility
        visits / 25000.0,                            # 18 cap proximity
        session * (favorites / max(visits, 1.0)),    # 19 session x fav rate
    ]


def breakout_probability(feats):
    """Logistic P(breakout) from raw features."""
    z = LOGI_W[-1]
    for j, x in enumerate(feats):
        z += LOGI_W[j] * (x - MU[j]) / SD[j]
    z = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def ridge_prediction(feats):
    """Predicted log10(end-of-30-days visits + 1) from raw features."""
    y = RIDGE_W[-1]
    for j, x in enumerate(feats):
        y += RIDGE_W[j] * (x - MU[j]) / SD[j]
    return y


def fractional_ranks(values):
    """Each value's fractional rank in [0, 1]: the share of values
    strictly below it plus half the share tied with it."""
    n = len(values)
    if n == 0:
        return []
    out = []
    for v in values:
        below = sum(1 for u in values if u < v)
        tied = sum(1 for u in values if u == v)
        out.append((below + 0.5 * tied) / n)
    return out


def rank_snapshot(snapshot):
    """Ranked list of eligible game ids for one snapshot."""
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    if drift <= DRIFT_MAX:
        return []  # dead week: nothing breaks out
    ids = []
    probs = []
    preds = []
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_MAX_VISITS:
            continue
        feats = game_features(g, drift)
        ids.append(g["id"])
        probs.append(breakout_probability(feats))
        preds.append(ridge_prediction(feats))
    if not ids:
        return []
    fr_p = fractional_ranks(probs)
    fr_r = fractional_ranks(preds)
    scored = [(ids[i], BLEND_LOGI * fr_p[i] + BLEND_RIDGE * fr_r[i])
              for i in range(len(ids))]
    k = int(round(sum(probs)))
    k = max(2, min(MAX_PICKS, k, len(scored)))
    scored.sort(key=lambda t: (-t[1], t[0]))
    return [gid for gid, _ in scored[:k]]


def main():
    if not os.path.isdir(INPUT_DIR):
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        out_name = name[:-3] + ".out"
        try:
            with open(os.path.join(INPUT_DIR, name),
                      encoding="utf-8") as fh:
                snapshot = json.load(fh)
            ranked = rank_snapshot(snapshot)
        except Exception:
            ranked = []
        with open(os.path.join(OUTPUT_DIR, out_name), "w",
                  encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
