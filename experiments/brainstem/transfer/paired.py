"""Paired analysis with an independent adapter training run as the sampling unit."""

import csv
import math
from statistics import mean, stdev

from .design import STREAMS, TRAINING_SEEDS


def interval(effects):
    """Two-sided Student interval and exact binomial sign test, excluding exact ties."""
    if len(effects) != len(TRAINING_SEEDS) or not all(map(math.isfinite, effects)):
        raise ValueError("Expected all eight finite paired training means")
    # scipy.stats.t.ppf(0.975, df=7). Keep replay and the main test NumPy-only.
    critical = 2.3646242515927844
    estimate = mean(effects)
    margin = critical * stdev(effects) / math.sqrt(len(effects))
    wins = sum(int(v > 0) for v in effects)
    losses = sum(int(v < 0) for v in effects)
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return dict(estimate=estimate, lower=estimate - margin, upper=estimate + margin,
                positive=wins, negative=losses, ties=len(effects) - n,
                sign_p=min(1.0, 2 * tail))


def paired_seed(folder, seed):
    records = {}
    with (folder / "simulation" / "matched.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["branch"] != "repair" or row["visits"] != "0" or row["method"] not in ("direct", "process"):
                continue
            key = int(row["stream"]), int(row["flip"]), row["method"]
            if key in records or int(row["training"]) != seed:
                raise ValueError(f"Duplicate or misallocated primary pair {seed}, {key}")
            records[key] = row
    pairs = []
    for stream in range(STREAMS):
        for flip in (0, 1):
            direct, process = [records[stream, flip, method] for method in ("direct", "process")]
            if direct["health"] != process["health"] or not 0 < float(direct["health"]) <= 100:
                raise ValueError("Unpaired primary exposure")
            a, b = float(direct["regret"]), float(process["regret"])
            if min(a, b) < -1e-12 or not math.isfinite(a - b):
                raise ValueError("Invalid regret")
            pairs.append(dict(training=seed, stream=stream, flip=flip, health=float(direct["health"]),
                              direct=a, process=b, delta=a - b))
    if len(records) != 2 * len(pairs):
        raise ValueError("Unexpected stream or preference assignment")
    return pairs


def primary(root):
    pairs, means = [], []
    for seed in TRAINING_SEEDS:
        rows = paired_seed(root / str(seed), seed)
        pairs.extend(rows)
        means.append(dict(training=seed, pairs=len(rows),
                          **{k: mean(row[k] for row in rows) for k in ("direct", "process", "delta")}))
    result = interval([row["delta"] for row in means])
    result.update(pairs=len(pairs), seeds=len(means), direct=mean(r["direct"] for r in means),
                  process=mean(r["process"] for r in means))
    return pairs, means, result
