"""Fresh-training replication of the cost of resetting pair records at replacement."""

import argparse
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

from ..run import write_json
from .audit import validate_bank
from .blind import write_rows
from .design import HELD_OUT, N, STREAMS
from .paired import interval
from .policy import Learner
from .simulate import digest
from .trial import Bank, evaluate, exposure
from .verify_primary import fit, probe


SEEDS = (12091, 13101, 14111, 15121, 16131, 17141, 18151, 19161)
METHODS = ("direct", "process")
METRICS = ("health", "regret", "timely", "silent", "forecast_mse")
RECORDS = ("bank.json", "reader.npz", "utterances.csv", "prefixes.jsonl.gz", "pairs.csv")


def observations(bank, seed, stream, flip):
    rng = np.random.default_rng([seed, stream, 7322])
    draws = rng.random((2 * (N - 1), 4))
    actions = np.column_stack([rng.permutation(np.arange(1, N)) for _ in range(2)]).ravel()
    agents = {method: Learner(method, seed, bank.width) for method in METHODS}
    health = 100.0
    trace = []
    for turn, (action, draw) in enumerate(zip(actions, draws, strict=True)):
        person = turn % 2
        case = bank.online(0, person, draw[0])
        event = exposure(agents, case, "additive", person ^ flip, health, action, draw)
        health = event["after"]
        if health <= 0:
            raise ValueError("Incomplete replication prefix")
        trace.append(event)
    return trace, agents, health


def paired_effect(bank, cases, seed, stream, flip):
    trace, agents, health = observations(bank, seed, stream, flip)
    key = dict(training=seed, stream=stream, flip=flip)
    result = dict(**key, health=health)
    errors = []
    for reset, label in ((False, "keep"), (True, "reset")):
        copies = deepcopy(agents)
        if reset:
            for agent in copies.values():
                agent.transition("repair")
        fitted = fit(cases, trace, reset_pairs=reset)
        code = HELD_OUT[stream % len(HELD_OUT)]
        independent = [row for case in cases if case["pair"] == 0 and case["code"] == code
                       for row in probe(case, flip, *fitted)]
        for row in evaluate(copies, bank.probes(0, stream), "dedicated", flip, health):
            method = row["method"]
            rows = [r for r in independent if r["method"] == method]
            if len(rows) != 4:
                raise ValueError("Expected two partners crossed with two tones")
            row["health"] = health
            for field in METRICS:
                errors.append(abs(row[field] - mean(r[field] for r in rows)))
            result[f"{method}_{label}"] = row["regret"]
        result[f"delta_{label}"] = result[f"direct_{label}"] - result[f"process_{label}"]
    result["max_error"] = max(errors)
    if not np.isfinite(errors).all() or result["max_error"] > 1e-10:
        raise ValueError(f"Replication reconstruction mismatch at {key}")
    for method in METHODS:
        result[f"{method}_cost"] = result[f"{method}_reset"] - result[f"{method}_keep"]
    result["interaction"] = result["process_cost"] - result["direct_cost"]
    return dict(**key, trace=trace), result


def measure(folder, seed, *, replay=False):
    manifest = folder / "replication.json"
    if replay:
        if json.loads(manifest.read_bytes()) != {name: digest(folder / name) for name in RECORDS}:
            raise ValueError("Changed replication inputs or outputs")
    data = json.loads((folder / "bank.json").read_bytes())
    if data["metadata"]["seed"] != seed or seed not in SEEDS:
        raise ValueError("Unexpected replication seed")
    validate_bank(folder, data)
    bank = Bank(data["cases"])
    prefixes, rows = [], []
    for stream in range(STREAMS):
        for flip in (0, 1):
            prefix, row = paired_effect(bank, data["cases"], seed, stream, flip)
            prefixes.append(prefix)
            rows.append(row)
    traces = folder / "prefixes.jsonl.gz"
    table = folder / "pairs.csv"
    if replay:
        with gzip.open(traces, "rt", encoding="utf-8") as f:
            if list(map(json.loads, f)) != prefixes:
                raise ValueError("Replication prefix replay diverged")
        with table.open(encoding="utf-8-sig") as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in rows]:
                raise ValueError("Replication estimates diverged")
    else:
        with gzip.open(traces, "xt", encoding="utf-8") as f:
            for prefix in prefixes:
                f.write(json.dumps(prefix, ensure_ascii=False, allow_nan=False) + "\n")
        write_rows(table, rows)
        write_json(manifest, {name: digest(folder / name) for name in RECORDS})
    print(f"{seed}: {len(rows)} pairs, {len(rows)*4} losses independently reconstructed, replay={replay}")
    return rows


def summarize(root, output):
    by_seed = []
    for seed in SEEDS:
        rows = measure(root / str(seed), seed, replay=True)
        measures = rows[0].keys() - {"training", "stream", "flip", "max_error"}
        by_seed.append(dict(training=seed, pairs=len(rows), max_error=max(r["max_error"] for r in rows),
                            **{k: mean(r[k] for r in rows) for k in sorted(measures)}))
    for row in by_seed:
        row["other_seven"] = mean(r["interaction"] for r in by_seed if r is not row)
    result = interval([r["interaction"] for r in by_seed])
    result.update(pairs=sum(r["pairs"] for r in by_seed), seeds=len(by_seed),
                  min_other=min(r["other_seven"] for r in by_seed),
                  max_other=max(r["other_seven"] for r in by_seed),
                  max_error=max(r["max_error"] for r in by_seed))
    output.mkdir(exist_ok=False)
    write_rows(output / "seeds.csv", by_seed)
    write_json(output / "interaction.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for command in ("train", "measure", "replay"):
        item = sub.add_parser(command)
        item.add_argument("root", type=Path)
        item.add_argument("--seed", type=int, required=True, choices=SEEDS)
    summary = sub.add_parser("summarize")
    summary.add_argument("root", type=Path)
    summary.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize(args.root, args.output)
    elif args.stage == "train":
        from .generate import generate
        generate(args.root / str(args.seed), args.seed)
    else:
        measure(args.root / str(args.seed), args.seed, replay=args.stage == "replay")
