#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out -- at most ten eligible games (under 25,000 visits),
likeliest first.

Method, fitted on the competition's twelve public practice snapshots:

* Each game gets a robust 30-day projection. Robust (Theil-Sen)
  slopes of its log daily visits are fitted over a long window
  (12 days) and a short window (6 days), mixed 62:38, with spike
  days clipped to the window level first; the fitted growth is
  capped, because past growth regresses toward the platform
  average, and the recent level is projected forward 30 days.
* A small logistic model turns the projection, the game's level,
  favorites rate, session length, recency and shape of growth, and
  whether it is a steady grower, a fresh launch, or a fading spike
  into a breakout probability.
* The week itself is measured two ways: the median recent growth
  across all games (a deeply negative platform means a week where
  nothing breaks out, answered with an empty list), and a week
  signal from mature games' first-half versus second-half totals,
  which sets the expected number of breakouts. The number of picks
  is the length that maximises the expected rank-discounted score
  under that expectation, so quiet weeks get a short list and viral
  weeks a full one.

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
    0.472506, 0.183829, 0.240824, 0.226994, 0.234222, 0.211508,
    -0.02639, 0.087023, 0.209077, -0.132622, 0.110989, 0.310554,
    0.09742, -0.248247, 0.381485, 0.089024, 0.06744, 0.096904,
]
BIAS = -3.398356

P_FLOOR = 0.03        # minimum breakout probability to list a game
EMPTY_MED_SLOPE = -0.017  # platform median slope at/below which the week
                          # is treated as a no-breakout week
# Rank-discount weights, 1 / log2(rank + 1), for ranks 1..10.
DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]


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


def theil_sen(xs, ys):
    """Median pairwise slope: a robust trend that a single spike
    cannot drag around the way least squares can."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return median(slopes) if slopes else 0.0


def clip_spikes(pairs, factor=2.4):
    """Cap days far above their window's median down to that level,
    so one spike day does not set the trend."""
    vals = [x for _, x in pairs]
    m = median(vals)
    if m <= 0:
        return pairs
    return [(i, min(x, factor * m)) for i, x in pairs]


def project(game):
    """Project the game's visits over the next 30 days.

    Returns (projection, level, recent_growth_factor).
    Theil-Sen slopes of the log daily visits over a long window
    (12 days) and a short window (6 days) are mixed 62:38 after
    spike days are clipped; future growth is capped, because past
    growth regresses toward the platform average.
    """
    daily = game["daily_visits"]
    nz = [(i, x) for i, x in enumerate(daily) if x > 0]
    if not nz:
        return 0.0, 0.0, 1.0
    long_w = clip_spikes(nz[-12:])
    short_w = clip_spikes(nz[-6:])
    slope_long = theil_sen([i for i, _ in long_w],
                           [math.log(x) for _, x in long_w])
    slope_short = theil_sen([i for i, _ in short_w],
                            [math.log(x) for _, x in short_w])
    slope = 0.62 * slope_long + 0.38 * slope_short
    growth = math.exp(slope) - 1.0
    growth = max(-0.06, min(0.13, growth))
    future = 1.0 + growth
    level = median([x for _, x in short_w[-3:]])
    total = 0.0
    step = level
    for _ in range(30):
        step *= future
        total += step
    return total, level, math.exp(slope_short)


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


def week_signal(games):
    """Median daily log growth of mature games (released at least
    14 days ago, 14-day total at least 140 visits): the log of the
    second-half total over the first-half total, divided by 7.
    On the practice weeks this sits near -0.02 with no breakouts,
    -0.01 in a quiet week, +0.005 in a normal week and +0.03 in a
    viral week, so it estimates how many breakouts to expect."""
    vals = []
    for game in games:
        daily = game["daily_visits"]
        if game["days_since_release"] < 14 or sum(daily) < 140:
            continue
        first = sum(daily[:7])
        last = sum(daily[-7:])
        if first <= 0 or last <= 0:
            continue
        vals.append(math.log(last / first) / 7.0)
    vals.sort()
    return vals[len(vals) // 2] if vals else 0.0


def rank_games(snapshot):
    games = snapshot.get("games", [])
    med_slope, _growers, n_slopes = platform_stats(games)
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
    signal = week_signal(games)
    if signal >= 0.02:
        expected_breakouts = 14
    elif signal >= 0.0:
        expected_breakouts = 6
    elif signal >= -0.013:
        expected_breakouts = 3
    else:
        expected_breakouts = 1
    # Choose the list length that maximises the expected score under
    # the rank-discount formula: each extra pick adds its probability
    # times its discount, but once the list is longer than the
    # expected breakouts it also grows the denominator.
    best_k, best_value = 1, -1.0
    for k in range(1, 11):
        num = sum(p * DISCOUNT[i] for i, (p, _) in enumerate(scored[:k]))
        den = sum(DISCOUNT[:max(k, expected_breakouts)])
        value = num / den
        if value > best_value:
            best_value, best_k = value, k
    ranked = [gid for p, gid in scored[:best_k] if p >= P_FLOOR]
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
