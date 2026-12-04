#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (from /input/<id>.in, or argv[1] for local runs) and
writes a ranked list of at most 10 eligible games (visits < 25000) predicted
to pass 100,000 total visits within 30 days, to /output/<id>.out
(or argv[2]).

Method: games are ranked by a weighted blend of two models on the same
20 features, both fitted on the 12 public practice snapshots shipped in
the bounty kit (2,325 eligible games, 68 breakouts): a logistic model
P(breakout | features) (weight 0.75) and a ridge model predicting
log10(30-day visits + 1) (weight 0.25). Leave-one-snapshot-out
cross-validation on the practice set: 10/12 pass at bar 0.4, mean DCG
score 0.64 (probability alone: 9/12, 0.63; naive top-10-by-growth
baseline: 0/12). The dead-week rule (drift <= 0.875 -> empty list)
passes all 3 practice no-breakout weeks. List length is the model's
expected breakout count (sum of probabilities, clamped to 2..10).

Deterministic: no randomness; ties broken by game id. Stdlib only.
"""
import json
import math
import os
import sys

# Fitted logistic model (20 features), trained on the kit's 12 practice
# snapshots. Feature order matches FEATURES below.
INTERCEPT = -5.712578472230807
COEF = [
        0.16486434058884308, -0.24039749640710117, 0.08976194716569018,
        -0.8225330082034575, 0.4500586527723006, 0.30095253887532086,
        -0.48721711365817866, 0.43173795183792996, 0.5734935612870657,
        -1.0778335998969433, 0.6440735708354548, 0.6836727361276029,
        1.02759401995458, -0.12204907916060437, -0.6518270062580862,
        0.13547212042198073, 0.058697208960106335, 0.8179052244394137,
        1.0850054585195057, 0.25472164174793654,
]
MU = [
        2.0464949409374382, 3.5005397248293693, 0.016171472912445705,
        0.01359050596459189, 0.052467210006016916, 0.6949354838709673,
        1.551636308641951, 0.8522580645161282, 0.35174475606993294,
        0.42822899942125076, 1.182268785679785, 1.1169019519514627,
        2.0531341411552986, 2.0085349815995452, 1.5275216929390176,
        0.149247311827957, 4.971361185263072, 3.9661112286986344,
        0.04558836245093817, -0.05281009707502366,
]
SD = [
        0.6714680958773309, 0.5710929919093934, 0.09773011782701338,
        0.09889849384389345, 0.029846974926636672, 0.3874067853600984,
        0.6869423068513243, 0.2876971381497669, 0.2664281523962454,
        0.27726483475810765, 0.48978518648399305, 0.29024724812834796,
        0.6822803567168756, 0.6524145490814109, 2.485153431531955,
        0.22560426175690904, 0.031041957611389292, 0.6010954936280342,
        0.24446925371019596, 0.3605358320297639,
]

MINPICKS = 2       # always pick at least this many in a live week
MAXPICKS = 10
DEAD_DRIFT = 0.875  # platform drift at/below this -> no-breakout week
BLEND_W = 0.75      # weight of the logistic rank in the rank blend

# Ridge model predicting log10(30-day visits + 1) on the same 20 features
# (l2=10.0, fitted on the 12 practice snapshots). Its normalisation is the
# same data's MU/SD above, so only its weights are stored: RIDGE_W[0] is
# the intercept, RIDGE_W[1:] the per-feature coefficients.
RIDGE_W = [
        3.9302950569840456, -0.33586339518683656, 0.15513908942037652,
        0.09009691382156271, -0.07141255611559166, 0.02057580352351004,
        0.02311403602002439, -0.0557268580607716, -0.01844811564054409,
        0.08148404432158098, -0.10593271006084773, 0.04346466534216096,
        0.029007013198880115, 0.3816273212146641, 0.016814587699288796,
        -0.11383072275958678, 0.016058508161051425, -0.008952731733119517,
        0.35149431049847074, 0.00840366450637666, -0.005675624948777827,
]


def log10(x):
    return math.log10(x)


def features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    act = [x for x in d if x > 0]
    na = len(act)
    visits = g["visits"]
    last = d[-1]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    tot = sum(d)
    # log-linear daily growth slope over active days
    xs = [i for i, x in enumerate(d) if x > 0]
    ys = [math.log(x) for x in d if x > 0]
    slope = 0.0
    if len(xs) >= 2:
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    slope40 = max(-0.4, min(0.4, slope))
    first = act[0] if act else 0
    end_start = 0.0
    if first > 0 and last > 0:
        end_start = max(-0.4, min(0.4, math.log(last / first) / max(na - 1, 1)))
    fav = g["favorites"] / visits if visits else 0.0
    share3 = sum(d[-3:]) / tot if tot else 0.0
    spike = (max(d) / (tot / n)) if tot else 0.0
    # 30-day log-growth projection (rate = last-3 mean, growth decays 0.90/day).
    # Growth factor is 1.0 when fewer than 3 active days (slope unreliable).
    r = math.exp(max(-0.5, min(0.5, slope))) if na >= 3 else 1.0
    rate = last3
    proj_total = 0.0
    cur = rate
    for t in range(30):
        proj_total += cur
        cur *= 1.0 + (r - 1.0) * (0.90 ** t)
        if cur > rate * 8.0:
            cur = rate * 8.0
    proj = visits + proj_total
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else last3
    streak = 0
    for a, b in zip(act[-5:-1], act[-4:]):
        if b > a:
            streak += 1
        else:
            break
    return [
        log10(last3 + 1.0),
        log10(visits + 1.0),
        slope40,
        end_start,
        min(fav, 0.3),
        g["avg_session_min"] / 20.0,
        log10(g["days_since_release"]),
        na / 14.0,
        share3,
        min(spike, 6.0) / 6.0,
        last3 / last7 if last7 > 0 else 0.0,
        drift,
        log10(last + 1.0),
        log10(last7 + 1.0),
        last3 / prev3 if prev3 > 0 else 1.0,
        streak / 4.0,
        log10(max(100000 - visits, 1)),
        log10(proj + 1.0),
        slope40 * log10(last3 + 1.0),
        (last - act[-2]) / last if last > 0 and len(act) >= 2 else 0.0,
    ]


def prob(feat):
    z = INTERCEPT
    for c, m, s, x in zip(COEF, MU, SD, feat):
        z += c * (x - m) / s
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def outcome(feat):
    """Predicted log10(30-day visits + 1) from the ridge model."""
    z = RIDGE_W[0]
    for c, m, s, x in zip(RIDGE_W[1:], MU, SD, feat):
        z += c * (x - m) / s
    return z


def platform_drift(games):
    d0 = d13 = 0
    for g in games:
        if g["visits"] >= 25000:
            d0 += g["daily_visits"][0]
            d13 += g["daily_visits"][-1]
    return d13 / d0 if d0 else 1.0


def rank(snapshot):
    games = snapshot["games"]
    drift = platform_drift(games)
    if drift <= DEAD_DRIFT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        f = features(g, drift)
        scored.append((prob(f), outcome(f), g["id"]))
    # Rank by a weighted blend of the two rankers: the logistic breakout
    # probability (weight BLEND_W) nudged by the ridge predicted outcome
    # (weight 1-BLEND_W). LOSO on practice: 10/12 pass at bar 0.4, mean DCG
    # 0.641, vs 9/12 / 0.629 for probability alone; the weight sits in the
    # middle of a stable plateau (w 0.70-0.85 all give 10/12), so it is not
    # a tuned spike. Ties broken by game id, deterministically.
    by_prob = sorted(scored, key=lambda t: (-t[0], t[2]))
    by_outcome = sorted(scored, key=lambda t: (-t[1], t[2]))
    rp = {gid: i for i, (_, _, gid) in enumerate(by_prob)}
    ro = {gid: i for i, (_, _, gid) in enumerate(by_outcome)}
    blended = sorted(scored, key=lambda t: (
        BLEND_W * rp[t[2]] + (1.0 - BLEND_W) * ro[t[2]], t[2]))
    # List length follows the expected number of breakouts: the sum of the
    # model's probabilities over all eligible games. This maximises expected
    # DCG (validated on practice: same 9/12 LOSO passes as a fixed 0.12
    # floor, slightly higher mean score, and it adapts to quiet vs viral
    # weeks instead of over-picking on quiet ones).
    k = int(round(sum(p for p, _, _ in scored)))
    k = max(MINPICKS, min(MAXPICKS, k))
    return [gid for _, _, gid in blended[:k]]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        in_path = os.path.join("/input", ins[0])
        os.makedirs("/output", exist_ok=True)
        out_path = os.path.join("/output", ins[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
