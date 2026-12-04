# Undervisited Radar

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"** ($500, Forecasting, program/v1).

The program reads one snapshot of Roblox games (`/input/<id>.in`) and writes
a ranked list of at most 10 eligible games (`visits < 25,000`) predicted to
pass 100,000 total visits within 30 days (`/output/<id>.out`).

## Method

A logistic-regression forecaster, `P(breakout | features)`, fitted on the
12 public practice snapshots shipped in the bounty kit (2,325 eligible
games, 68 breakouts). Features are per-game momentum, level and persistence
signals (recent daily-visit level and growth slope, favourites rate, session
length, age, spike behaviour, a 30-day log-growth projection) plus the
week's platform drift measured on established games.

Policy:

- Platform drift ≤ 0.875 → output an empty list (a no-breakout week; in
  practice data dead weeks drift 0.813–0.823 vs quiet weeks ≥ 0.927).
- Otherwise rank eligible games by predicted probability and output the top
  *k*, where *k* is the model's expected breakout count (sum of
  probabilities, clamped to 2–10) — list length adapts to quiet vs viral
  weeks instead of over-picking.

## Local validation (kit checker, bar 0.4)

| case | score | | case | score |
|---|---|---|---|---|
| ex1 | 1.00 ✓ | | p07 | 0.57 ✓ |
| p01 | 0.00 ✗ | | p08 | 0.93 ✓ |
| p02 | 0.30 ✗ | | p09 | 0.74 ✓ |
| p03 | 0.77 ✓ | | p10 | 1.00 ✓ |
| p04 | 0.34 ✗ | | p11 | 1.00 ✓ |
| p05 | 0.49 ✓ | | p12 | 1.00 ✓ |
| p06 | 0.53 ✓ | | | |

In-sample: 9/12 practice pass. Honest leave-one-snapshot-out estimate:
9/12 pass, mean DCG 0.62 (naive top-10-by-growth baseline: 0/12).
Deterministic (byte-identical repeat runs); ~0.04 s per case (cap 2 s).

## Files

- `main.py` — the whole entry (Python 3.13, stdlib only).
- `.makefun/owner.json` — claim file for the entry wallet.
