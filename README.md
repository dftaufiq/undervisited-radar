# Undervisited Radar

Ranks the Roblox games under 25,000 visits that are most likely to
pass 100,000 visits within the next 30 days.

![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/reward.svg)

Bounty: [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
on [make.fun](https://make.fun) · referral: https://make.fun/r/bqc0tvks

## How it works

For each snapshot in `/input/<id>.in`, `main.py` writes
`{"ranked": [...]}` to `/output/<id>.out` — at most 10 eligible game
ids, likeliest breakout first.

- **Features.** Each eligible game is described by 20 features:
  visit level, last-3-day mean, log-linear growth slopes (full
  window, first and last 7 days), half-window momentum, last-day
  jump, favorites rate and level, average session length, age, spike
  ratio, last-day share, a geometric 30-day projection, the platform
  drift, active-day share, acceleration, log-diff volatility, cap
  proximity (visits / 25,000), and a session × favorites-rate
  interaction.
- **Model.** Two regressions, both fitted offline on the bounty's 12
  practice snapshots (2,325 eligible games, 68 breakouts) on
  standardized features: a logistic regression estimating P(breakout)
  per game (IRLS, L2 = 1.0), and a ridge regression (l2 = 10.0)
  predicting log10(end-of-30-days visits + 1). Games are ranked by a
  fractional-rank blend of the two (0.75 logistic, 0.25 ridge). The
  fitted constants are baked into `main.py`, so the program is
  self-contained and deterministic.
- **Dead weeks.** The drift of established games (visits ≥ 25,000) —
  their summed last-day visits over summed first-day visits —
  separates weeks where nothing breaks out: at drift ≤ 0.875 the
  program answers with an empty list.
- **List length.** The number of picks adapts to the expected number
  of breakouts: k = round(Σ P) clamped to 2..10.

## Running

Python 3, standard library only, no network:

    python3 main.py

reads every `/input/*.in` and writes the matching `/output/*.out`.
Each run is deterministic: the same snapshot always yields the same
bytes.

## License

MIT — see `LICENSE`.
