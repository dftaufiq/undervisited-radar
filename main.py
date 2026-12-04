"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of game ids to /output/<id>.out: the games under 25,000 visits
most likely to pass 100,000 visits within the 30 days after the snapshot.

Method
------
Two regressions were fitted offline on the kit's 12 public practice
snapshots (2,325 eligible games, 68 breakouts) and their weights are baked
in below, so this program is fully self-contained and deterministic:

* a logistic regression estimating P(breakout) per game, and
* a ridge regression (l2 = 10) predicting log10 of the game's total
  visits 30 days later.

Both models share one 20-feature view of a game (levels, momentum,
log-linear slopes, favorites rate, session length, age, spike shape, a
geometric 30-day projection, and the platform-wide drift of established
games) standardized with the training pool's means and standard
deviations. The final rank blends the two models' fractional ranks:
0.75 for the logistic probability, 0.25 for the ridge prediction.

A week where nothing breaks out is recognized from the established
games' drift: when their combined last-day visits fall to 0.875 or less
of their combined first-day visits, the platform is contracting and the
program answers with an empty list. Otherwise it lists
k = round(sum of breakout probabilities) games, clamped to 2..10.
"""

import json
import math
import os
import sys

# Fitted constants (see the module docstring): feature means and standard
# deviations of the practice pool, then intercept-first weight vectors.
MU = [3.50054, 2.053134, 2.046495, 0.609526, 0.053647, 0.077803, 0.067254,
      0.052467, 2.15799, 13.89871, 1.551636, 2.800747, 0.142304, 4.649546,
      1.116902, 0.852258, 0.038944, 0.279427, 0.246005, 0.867821]
SD = [0.571093, 0.68228, 0.671468, 1.128316, 0.088735, 0.180119, 0.424922,
      0.029847, 0.614314, 7.748136, 0.686942, 2.470431, 0.178069, 1.229724,
      0.290247, 0.287697, 0.233458, 0.256407, 0.255202, 0.8429]
LOG_W = [-6.312945, -0.096346, 0.288306, 0.72502, 0.334844, -0.198267,
         0.81116, 0.731529, 0.415924, 1.032242, 0.67035, -0.856909,
         -1.038806, 0.24931, 1.985301, 0.621835, -0.978535, -0.816735,
         -2.639513, -0.514139, -0.488093]
RIDGE_W = [3.930295, 0.242128, 0.015426, 0.183513, 0.230764, -0.151725,
           0.103077, 0.024812, -0.002471, 0.085792, 0.026772, -0.010068,
           -0.064714, 0.100518, 0.252122, 0.040207, -0.128001, -0.243505,
           -0.323865, -0.033348, -0.009125]

DRIFT_LIMIT = 0.875   # at or below this established-game drift: quiet week
W_PROB = 0.75         # blend weight of the logistic rank
W_RIDGE = 0.25        # blend weight of the ridge rank
VISIT_CAP = 25000     # games at or above this many visits are ineligible


def _slope(xs, ys):
    """Least-squares slope of ys on xs; 0.0 when degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def platform_drift(games):
    """Total last-day / first-day visits of the established games.

    Established means at or above the eligibility cap. Returns the
    neutral 1.0 when no established game is present.
    """
    num = 0
    den = 0
    for g in games:
        if g.get("visits", 0) >= VISIT_CAP:
            d = g.get("daily_visits") or []
            if d:
                num += d[-1]
                den += d[0]
    return num / den if den > 0 else 1.0


def game_features(g, drift):
    """The shared 20-feature view of one game."""
    d = [float(x) for x in (g.get("daily_visits") or [0])]
    n = len(d)
    visits = float(g.get("visits", 0))
    favs = float(g.get("favorites", 0))
    sess = float(g.get("avg_session_min", 0.0))
    age = float(g.get("days_since_release", 1))

    logd = [math.log10(x + 1.0) for x in d]
    slope_all = _slope(list(range(n)), logd)
    h = n // 2
    first = d[: n - h]
    last = d[n - h:]
    mom = math.log10((sum(last) + 1.0) / (sum(first) + 1.0))
    slope_last = _slope(list(range(len(last))),
                        [math.log10(x + 1.0) for x in last])
    slope_first = _slope(list(range(len(first))),
                         [math.log10(x + 1.0) for x in first])
    last3 = sum(d[-3:]) / len(d[-3:])
    mean_all = sum(d) / n
    fav_rate = favs / visits if visits > 0 else 0.0

    # Geometric projection of total visits 30 days out: keep compounding
    # the most recent day at the fitted log-linear growth rate (clipped).
    r = math.exp(max(-0.25, min(0.25, slope_all * math.log(10.0))))
    extra = 0.0
    lvl = d[-1]
    for _ in range(30):
        lvl *= r
        extra += lvl
    proj_log = math.log10(visits + extra + 1.0)

    diffs = [logd[i + 1] - logd[i] for i in range(n - 1)]
    if len(diffs) >= 2:
        md = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((x - md) ** 2 for x in diffs) / len(diffs))
    else:
        vol = 0.0

    return [
        math.log10(visits + 1.0),
        math.log10(d[-1] + 1.0),
        math.log10(last3 + 1.0),
        mom,
        slope_all,
        slope_last,
        math.log10((d[-1] + 1.0) / (d[-2] + 1.0)) if n >= 2 else 0.0,
        fav_rate,
        math.log10(favs + 1.0),
        sess,
        math.log10(age),
        max(d) / (mean_all + 1.0),
        d[-1] / (sum(d) + 1.0),
        proj_log,
        drift,
        sum(1 for x in d if x > 0) / n,
        slope_last - slope_first,
        vol,
        visits / 25000.0,
        sess * fav_rate,
    ]


def _score(w, feats):
    s = w[0]
    for j, f in enumerate(feats):
        s += w[j + 1] * (f - MU[j]) / SD[j]
    return s


def _frac_rank(values):
    """Fractional rank in [0, 1]: the best value gets 1.0, the worst 0.0."""
    n = len(values)
    order = sorted(range(n), key=lambda i: (-values[i], i))
    out = [0.0] * n
    for pos, i in enumerate(order):
        out[i] = (n - 1 - pos) / (n - 1) if n > 1 else 1.0
    return out


def rank_games(games):
    """Return the ranked shortlist of eligible game ids for a snapshot."""
    drift = platform_drift(games)
    if drift <= DRIFT_LIMIT:
        return []
    elig = [g for g in games if g.get("visits", 0) < VISIT_CAP]
    if not elig:
        return []
    probs = []
    preds = []
    for g in elig:
        feats = game_features(g, drift)
        s = _score(LOG_W, feats)
        probs.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s)))))
        preds.append(_score(RIDGE_W, feats))
    rp = _frac_rank(probs)
    rr = _frac_rank(preds)
    blend = [W_PROB * rp[i] + W_RIDGE * rr[i] for i in range(len(elig))]
    order = sorted(range(len(elig)), key=lambda i: (-blend[i], elig[i]["id"]))
    k = int(round(sum(probs)))
    k = max(2, min(10, k, len(elig)))
    return [elig[i]["id"] for i in order[:k]]


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_games(snap.get("games", []))
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
