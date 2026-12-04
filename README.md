# Undervisited Radar

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks Roblox games under 25,000 visits by how likely they are to pass 100,000 visits within 30 days, from one snapshot of game records.

## Method

A weighted rank blend of two models trained on the 12 public practice snapshots in the bounty kit (2,325 eligible games, 68 breakouts):

- A logistic model P(breakout | 20 features) — per-game momentum, level and persistence signals plus the week's platform drift.
- A ridge model predicting log10(30-day visits + 1) from the same 20 features.
- Final order: 0.75 * rank by breakout probability + 0.25 * rank by predicted outcome, ties broken by game id.
- A dead-week rule: when the platform drift of established games is at or below 0.875, the answer is an empty list.
- List length adapts to the expected breakout count (sum of probabilities, clamped to 2..10).

Leave-one-snapshot-out on the practice set: 10/12 pass at bar 0.4, mean DCG 0.64. Local checker on the 13 public examples: 11/13 pass, mean DCG 0.672.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

Reads one snapshot JSON and writes `{"ranked": [...]}` — at most 10 eligible game ids, likeliest first. Stdlib only, deterministic, no network.

Bounty: https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

Optional: earn referral rewards, a second way to make money — https://make.fun/r/bqc0tvks
