#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out -- at most ten eligible games (under 25,000 visits),
likeliest first.

Method, fitted on the competition's twelve public practice snapshots:

* Each game gets a robust 30-day projection. A log-linear trend is
  fitted to its daily visits (recent window weighted more, spike days
  dropped), the fitted growth is shrunk toward the platform average,
  and the last-days level is projected forward 30 days.
* A small logistic model turns the projection, the game's level,
  favorites rate, session length, recency and shape of growth, and
  whether it is a steady grower, a fresh launch, or a fading spike
  into a breakout probability.
* The platform as a whole is measured too: when the median recent
  growth across all games is deeply negative, the week looks like one
  where nothing breaks out, and the answer is the empty list. The
  number of picks adapts to how many growing games the week holds.

Standard library only, no network, deterministic.
"""

import json
import math
import os

# Logistic weights fitted on the twelve public practice snapshots
# (250 gradient-descent passes, L2 0.02). Feature order:
#   log_ratio, log_ratio110, log_level/5, favr*10, sess/20,
#   favr*sess/2, days/60, nz/14, log(recent_growth), momentum, slope3,
#   is_steady, is_launch, is_decay, is_steady*log_ratio,
#   is_launch_day1, is_launch_day1*favr*10, is_launch_day1*sess/20
WEIGHTS = [
    0.481002, 0.256691, 0.25056, 0.234302, 0.236463, 0.215421,
    -0.011186, 0.086499, 0.290148, 0.101955, 0.105706, 0.275801,
    0.097131, -0.216656, 0.333671, 0.08881, 0.06751, 0.096916,
]
BIAS = -3.394531

P_FLOOR = 0.05        # minimum breakout probability to list a game
EMPTY_MED_SLOPE = -0.017  # platform median slope at/below which the week
                          # is treated as a no-breakout week


def median(xs):
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ys[n // 2])
    return 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def logfit_slope(xs, ys):
    """Least-squares slope of ys against xs (both lists of numbers)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def classify(daily, days_since_release):
    """steady: sustained growth; launch: only a few days of history;
    decay: peaked days ago and now falling."""
    nz = sum(1 for x in daily if x > 0)
    if days_since_release <= 4 and nz <= 4:
        return "launch"
    peak = max(daily) if daily else 0
    if peak > 0 and daily.index(peak) <= len(daily) - 3 \
            and daily[-1] < 0.7 * peak:
        return "decay"
    return "steady"


def project(game):
    """Project the game's visits over the next 30 days.

    Returns (projection, level, recent_growth_factor).
    A log-linear trend is fitted to the recent window with spike days
    (far above the window median) dropped; the trend blends the
    recent window with the full window; future growth is capped,
    because past growth regresses toward the platform average.
    """
    daily = game["daily_visits"]
    nz = [(i, x) for i, x in enumerate(daily) if x > 0]
    if not nz:
        return 0.0, 0.0, 1.0
    win = nz[-7:]
    med_win = median([x for _, x in win])
    keep = [(i, x) for i, x in win if x <= 2.0 * med_win or med_win == 0]
    if len(keep) < 2:
        keep = win
    slope_rec = logfit_slope([i for i, _ in keep],
                             [math.log(x) for _, x in keep])
    slope_full = logfit_slope([i for i, _ in nz],
                              [math.log(x) for _, x in nz])
    slope = 0.7 * slope_rec + 0.3 * slope_full
    growth = math.exp(slope) - 1.0
    growth = max(-0.06, min(0.13, growth))
    future = 1.0 + growth
    level = median([x for _, x in keep[-3:]])
    total = 0.0
    step = level
    for _ in range(30):
        step *= future
        total += step
    return total, level, math.exp(slope_rec)


def game_features(game):
    daily = game["daily_visits"]
    visits = game["visits"]
    proj, level, _recent_g = project(game)
    need = 100000 - visits
    ratio = proj / need if need > 0 else 99.0
    proj110 = level * sum(1.10 ** t for t in range(1, 31))
    ratio110 = proj110 / need if need > 0 else 99.0
    kind = classify(daily, game["days_since_release"])
    nz = sum(1 for x in daily if x > 0)
    last3 = median(daily[-3:]) if any(daily) else 0.0
    prev3 = median(daily[-6:-3]) if len(daily) >= 6 and any(daily[-6:-3]) \
        else last3
    first7 = median(daily[:7]) if any(daily[:7]) else 0.0
    favr = game["favorites"] / visits if visits else 0.0
    sess = game["avg_session_min"]
    launch1 = 1.0 if game["days_since_release"] <= 1 else 0.0
    nz3 = [(i, x) for i, x in enumerate(daily) if x > 0][-3:]
    slope3 = logfit_slope([i for i, _ in nz3],
                          [math.log(x) for _, x in nz3]) \
        if len(nz3) >= 2 else 0.0
    recent_growth = (last3 / first7) if first7 > 0 else 1.0
    momentum = math.log(max(last3, 1.0) / max(prev3, 1.0)) \
        if prev3 > 0 else 0.0
    log_ratio = math.log(max(ratio, 0.01))
    steady = 1.0 if kind == "steady" else 0.0
    launch = 1.0 if kind == "launch" else 0.0
    decay = 1.0 if kind == "decay" else 0.0
    return [
        log_ratio,
        math.log(max(ratio110, 0.01)),
        math.log(max(level, 1.0)) / 5.0,
        favr * 10.0,
        sess / 20.0,
        favr * sess / 2.0,
        min(game["days_since_release"], 60) / 60.0,
        nz / 14.0,
        math.log(max(recent_growth, 0.05)),
        momentum,
        slope3,
        steady,
        launch,
        decay,
        steady * log_ratio,
        launch1,
        launch1 * favr * 10.0,
        launch1 * sess / 20.0,
    ]


def breakout_probability(game):
    feats = game_features(game)
    z = BIAS
    for w, x in zip(WEIGHTS, feats):
        z += w * x
    if z > 30.0:
        return 1.0
    if z < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def platform_stats(games):
    """Median recent-7-day log slope across all games, and how many
    games are growing strongly. Both describe the kind of week."""
    slopes = []
    growers = 0
    for game in games:
        daily = game["daily_visits"]
        nz = [(i, x) for i, x in enumerate(daily) if x > 0]
        if len(nz) < 7:
            continue
        win = nz[-7:]
        slope = logfit_slope([i for i, _ in win],
                             [math.log(x) for _, x in win])
        slopes.append(slope)
        if slope > 0.05 and median([x for _, x in win[-3:]]) > 100:
            growers += 1
    slopes.sort()
    med = slopes[len(slopes) // 2] if slopes else 0.0
    return med, growers, len(slopes)


def rank_games(snapshot):
    games = snapshot.get("games", [])
    med_slope, growers, n_slopes = platform_stats(games)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    # A week where the whole platform is drifting down hard is a
    # no-breakout week: an empty list is the only scoring answer.
    # (Needs enough games to trust the platform median; tiny snapshots
    # such as the brief's two-game example skip this rule.)
    if n_slopes >= 50 and med_slope <= EMPTY_MED_SLOPE:
        return []
    scored = sorted(
        ((breakout_probability(g), g["id"]) for g in eligible),
        key=lambda t: (-t[0], t[1]),
    )
    if growers >= 60:
        limit = 10
    elif growers >= 45:
        limit = 8
    elif growers >= 35:
        limit = 5
    else:
        limit = 4
    ranked = [gid for p, gid in scored if p >= P_FLOOR][:limit]
    if not ranked:
        # Weak week, but not a no-breakout week: still name the single
        # likeliest game rather than score a certain zero.
        ranked = [scored[0][1]]
    return ranked


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no input file in /input")
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
