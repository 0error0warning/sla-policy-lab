"""Rebuild the primary endpoint from the executed prefix by a batch ridge fit.

This check bypasses the online learner, bank indexing, evaluator and replay code.
It uses the original text-only listener and the prespecified training design.
"""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from ..world import ACTIONS, AGE, BEHAVIORS, LOAD, willingness
from .design import HELD_OUT, N, ONLINE, PAIR_START, STREAMS, TRAINING_SEEDS, event_code


def row(case, history, health, action, timely):
    damage = 1 - health / 100
    one_hot = np.arange(N) == action
    return np.concatenate(([1, damage, damage**2], case["social"], case["current"], history,
                           one_hot, damage * one_hot, [timely - 0.5]))


def cost(text, health):
    # Check that an unclipped one-step accounting is valid throughout the primary prefix.
    effort = (0.05 + 0.009 * len(text)) * (1 + 4 * (1 - health / 100)**2) if text else 0.0
    if health <= effort + AGE + LOAD:
        raise ValueError("Terminal clipping would invalidate the primary decomposition")
    return effort


def fit(cases, trace, *, reset_pairs=True):
    history = np.zeros((2, len(cases[0]["current"])))
    events = 2 ** len(BEHAVIORS)
    expressed = np.eye(events)[[event_code(name) for name in ACTIONS]]
    agreement = np.zeros((2, events, 2))
    modules = np.zeros((2, N, 2))
    seen = set()
    helped = agreed = 0
    health = 100.0
    rows, rewards = [], []
    for turn, event in enumerate(trace):
        person = turn % 2
        case = cases[event["case"]]
        action = ACTIONS.index(event["action"])
        response = event["response"]
        text, reading = case["texts"][action], case["readings"][action]
        if (not action or case["pair"] or case["person"] != person or case["code"] not in ONLINE
                or not math.isclose(health, event["before"], rel_tol=0, abs_tol=1e-10)
                or (person, action) in seen or response not in (0, 1, 2)
                or (text, reading) != (event["text"], event["reading"])):
            raise ValueError("Incorrect primary exposure")
        seen.add((person, action))
        timely = int(response == 2)
        effort = cost(text, health)
        rows.append(row(case, history[person], health, action, timely))
        rewards.append((LOAD * timely - effort) / (AGE + LOAD))
        health -= AGE + LOAD * (1 - timely) + effort
        if not math.isclose(health, event["after"], rel_tol=0, abs_tol=1e-10):
            raise ValueError("Primary exposure health mismatch")
        history[person] = case["history"][action][response]
        agreement[person, reading] += (int(response > 0), 1)
        helped += timely
        agreed += int(response > 0)
        # The primary swap resets paired modules. The replication also tests retention.
        if action < PAIR_START or not reset_pairs:
            expressed[action, reading] += 1
            modules[person, action] += (timely, 1)
    if len(seen) != 2 * (N - 1):
        raise ValueError("Incomplete primary history")
    x = np.asarray(rows)
    prior = np.zeros(x.shape[1])
    prior[-1] = 1
    dual = np.linalg.solve(np.eye(len(x)) + x @ x.T, rewards - x @ prior)
    weights = prior + x.T @ dual
    direct = (modules[:, :, 0] + 1) / (modules[:, :, 1] + 2)
    by_content = (agreement[:, :, 0] + 4 / 3) / (agreement[:, :, 1] + 2)
    process = (by_content @ expressed.T / expressed.sum(axis=1)) * ((helped + 1.5) / (agreed + 2))
    return health, weights, history, {"direct": direct, "process": process}


def probe(case, flip, health, weights, history, forecasts):
    person = case["person"]
    texts = case["texts"][:PAIR_START] + case["texts"][N:]
    timely = np.array([0.9 * willingness(person ^ flip, case["code"], text) for text in texts])
    effort = np.array([cost(text, health) for text in texts])
    values = (LOAD * timely - effort) / (AGE + LOAD)
    for method, forecast in forecasts.items():
        scores = [0.0]
        for action in range(1, N):
            features = row(case, history[person], health, action, forecast[person, action])
            scores.append(features @ weights)
        scaled = np.exp((np.array(scores) - max(scores)) / 0.07)
        p = scaled / scaled.sum()
        yield dict(method=method, health=health, regret=values.max() - p @ values,
                   timely=p @ timely, effort=p @ effort, silent=p[0], pair_mass=p[PAIR_START:].sum(),
                   forecast_mse=np.mean((forecast[person, 1:] - timely[1:])**2))


def read_primary(path, seed, streams):
    expected = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["branch"] != "repair" or row["visits"] != "0" or row["method"] not in ("direct", "process"):
                continue
            stream, flip = int(row["stream"]), int(row["flip"])
            key = stream, flip, row["method"]
            if (int(row["training"]) != seed or stream not in range(streams)
                    or flip not in (0, 1) or key in expected):
                raise ValueError(f"Misallocated or duplicate primary row at {seed}/{key}")
            expected[key] = row
    if len(expected) != 4 * streams:
        raise ValueError("Incomplete primary allocation")
    return expected


def reconstruct(folder, streams=STREAMS):
    data = json.loads((folder / "bank.json").read_bytes())
    seed, cases = data["metadata"]["seed"], data["cases"]
    sim = folder / "simulation"
    expected = read_primary(sim / "matched.csv", seed, streams)
    results = []
    with gzip.open(sim / "exposures.jsonl.gz", "rt", encoding="utf-8") as f:
        for record in map(json.loads, f):
            if record["branch"] != "additive":
                continue
            stream, flip = record["stream"], record["flip"]
            code = HELD_OUT[stream % len(HELD_OUT)]
            fitted = fit(cases, record["trace"])
            probes = [result for case in cases if case["pair"] == 0 and case["code"] == code
                      for result in probe(case, flip, *fitted)]
            for method in ("direct", "process"):
                sample = [r for r in probes if r["method"] == method]
                if len(sample) != 4 or record["training"] != seed:
                    raise ValueError("Wrong primary allocation")
                means = {k: np.mean([r[k] for r in sample]) for k in sample[0] if k != "method"}
                original = expected.pop((stream, flip, method), None)
                if original is None:
                    raise ValueError("Misallocated or duplicate primary history")
                differences = [abs(means[k] - float(original[k]))
                               for k in ("health", "regret", "timely", "silent", "forecast_mse")]
                if not all(map(math.isfinite, differences)) or max(differences) > 1e-10:
                    raise ValueError(f"Primary mismatch at {seed}/{stream}/{flip}/{method}: {differences}")
                results.append(dict(training=seed, stream=stream, flip=flip, method=method,
                                    **means, max_error=max(differences)))
    if expected or len(results) != 4 * streams:
        raise ValueError("Unpaired primary reconstruction")
    return results


def verify(root, output):
    rows = [row for seed in TRAINING_SEEDS for row in reconstruct(root / str(seed))]
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} primary means verified, max absolute error {max(r['max_error'] for r in rows):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.root, args.output)
