# Undervisited Radar

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) (prize $500).

## What it does

`main.py` reads one snapshot of Roblox game records from `/input/<id>.in`
and writes a ranked list of at most 10 game ids to `/output/<id>.out`:
the games under 25,000 total visits most likely to pass 100,000 visits
within the 30 days after the snapshot, likeliest first.

The ranking combines a robust projection of each game's next 30 days
(log-linear trend fitted on the recent window with spike days removed,
future growth shrunk toward the platform average) with a small
logistic model fitted on the competition's twelve public practice
snapshots. The model weighs the projected 30-day total against the
visits still needed, the game's level, favorites rate, session length,
recency of growth, and whether the game is a steady grower, a fresh
launch, or a fading spike. A platform-level check (median recent
growth across all games) detects weeks where nothing is likely to
break out and answers with an empty list, and the number of picks
adapts to how strong the week looks.

## Usage

```sh
python3 main.py
```

The program reads `/input/<id>.in` (the single `.in` file present in
`/input`) and writes `/output/<id>.out` as `{"ranked": [...]}`.
Python 3.13, standard library only, no network, deterministic.

## License

MIT — see [LICENSE](LICENSE).
