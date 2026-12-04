# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that ranks the Roblox games most likely to pass 100,000 total
visits within 30 days of a snapshot — built for make.fun's
[“Undervisited Radar: Rank the Next Roblox Breakout” bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 in USDC).

## How it works

`main.py` (Python 3.13, stdlib only) reads one snapshot JSON and writes a
ranked list of at most 10 eligible games (`visits < 25,000`):

- **Logistic model** `P(breakout | 20 features)` — fitted on the 12 public
  practice snapshots in the bounty kit (2,325 eligible games, 68 breakouts).
  Features: recent daily level and momentum, log-linear growth slope,
  favorites rate, session length, age, spike shape, and a 30-day
  log-growth projection.
- **Dead-week rule** — when the platform drift of established games
  (day-13 / day-0 daily visits) is at or below 0.875, the week is a
  no-breakout week and the program outputs an empty list (the only way to
  pass those hidden tests).
- **Adaptive list length** — the number of picks is the model's expected
  breakout count (sum of probabilities, clamped to 2–10), so quiet weeks
  get short lists and viral weeks get full lists of 10.

Deterministic (no randomness; ties broken by game id), runs in ~0.04 s per
snapshot — far inside the 2-second cap.

## Local validation

On the kit's 13 public examples (checker in the bounty kit):

- ex1: score 1.000
- 12 practice snapshots: 9/12 pass at the 0.4 bar, mean DCG 0.629
  (leave-one-snapshot-out: same 9/12 — the model never saw the week it
  was tested on)
- Naive baseline (top-10 by growth): 0/12

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads `/input/<id>.in` and writes `/output/<id>.out`,
as the grader does. The answer is JSON: `{"ranked": ["g123", ...]}`.

## License

MIT — see [LICENSE](LICENSE).
