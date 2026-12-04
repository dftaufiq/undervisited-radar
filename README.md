# Undervisited Radar

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/dftaufiq/undervisited-radar/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 visits that are most likely to pass 100,000
visits within the 30 days after the snapshot.

## How it runs

The program is a single self-contained Python 3 file (`main.py`, standard
library only, no network, no randomness). For each test case it reads the
snapshot from `/input/<id>.in` and writes its answer to
`/output/<id>.out` as `{"ranked": ["g123", ...]}` with at most 10 ids.

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py IN OUT     # same, with explicit input/output directories
```

## Method

Two regressions were fitted offline on the bounty's 12 public practice
snapshots (2,325 eligible games, 68 breakouts) and their weights are baked
into `main.py`:

- a **logistic regression** estimating each eligible game's probability of
  breaking out, and
- a **ridge regression** (l2 = 10) predicting the log10 of the game's
  total visits 30 days later.

Both share a 20-feature view of each game: visit levels, recent momentum,
log-linear growth slopes, favorites rate, average session length, age,
spike shape, a geometric 30-day projection of total visits, and the
platform-wide drift of established games. The final ranking blends the
two models' fractional ranks, 0.75 logistic and 0.25 ridge.

A week where nothing breaks out is detected from that drift: when the
established games' combined last-day visits fall to 0.875 or less of
their combined first-day visits, the platform is contracting and the
program answers with an empty list. Otherwise it lists
k = round(sum of breakout probabilities) games, clamped to 2..10, so
quiet weeks get short lists and viral weeks get full ones.

On the 13 public examples the program passes 12 (the brief's example at a
perfect 1.000 and 11 of the 12 practice snapshots at the 0.4 bar), with a
mean DCG of 0.697, and it runs in well under a tenth of a second per
snapshot against the 2-second cap.

## License

MIT — see `LICENSE`.

---

Built for [make.fun](https://make.fun). Optional: earn referral rewards, a
second way to make money — [make.fun/r/bqc0tvks](https://make.fun/r/bqc0tvks).
