"""Fresh-training test of neutral forecasts for unobserved combinations after replacement."""

import argparse
from copy import deepcopy
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np

from ..run import write_json
from ..world import ACTIONS, correct
from .audit import validate_bank, verify_event
from .blind import write_rows
from .design import HELD_OUT, HORIZON, N, PAIRS, PAIR_START, STREAMS, event_code
from .policy import Memory
from .replication import METRICS, observations
from .simulate import digest
from .trial import Bank, evaluate, execute, life_summary, prediction, sample
from .verify_primary import fit, probe


SEEDS = tuple(30001 + 1009 * i for i in range(32))
TARGETS = [event_code(action) for action in PAIRS]
CONTRASTS = ("direct_minus_fallback", "process_minus_fallback",
             "fallback_minus_direct_turns", "fallback_minus_direct_delivered")


class FallbackMemory(Memory):
    """Use the shared arrival estimate only when at least one source has evidence."""

    @classmethod
    def after_reset(cls, memory):
        copy = cls(memory.history.shape[1])
        for name, array in vars(memory).items():
            np.copyto(getattr(copy, name), array)
        return copy

    def predict(self, person, method):
        timely, extra = super().predict(person, method)
        if method != "process":
            return timely, extra
        untried = self.expression[PAIR_START:].sum(axis=1) == 1
        missing = self.contents[person, TARGETS].sum(axis=1) == 0
        timely[PAIR_START:] = np.where(untried & missing, 0.5, timely[PAIR_START:])
        return timely, extra


def independent(cases, trace, stream, flip):
    """Rebuild from observed words and labels, without calling the new memory class."""
    health, weights, history, forecasts = fit(cases, trace)
    forecasts["fallback"] = forecasts["process"].copy()
    observed = {(turn % 2, event["reading"]) for turn, event in enumerate(trace)}
    for person in (0, 1):
        for action in range(PAIR_START, N):
            if (person, event_code(ACTIONS[action])) not in observed:
                forecasts["fallback"][person, action] = 0.5
    code = HELD_OUT[stream % len(HELD_OUT)]
    return [row for case in cases if case["pair"] == 0 and case["code"] == code
            for row in probe(case, flip, health, weights, history, forecasts)]


def follow(learner, bank, health, flip, draws):
    trace = []
    for turn, draw in enumerate(draws):
        person = turn % 2
        case = bank.online(0, person, draw[0])
        choice = learner.decide(case.cue, health)
        action = sample(choice.probabilities, draw[1])
        feedback, event = execute(case, "dedicated", person ^ flip, health, action, draw)
        event.update(probabilities=choice.probabilities.tolist(), forecast=prediction(choice, action),
                     delivered=correct(feedback.text, case.code))
        verify_event(event, case, health, draw, person ^ flip)
        learner.observe(case.cue, choice, action, feedback)
        trace.append(event)
        health = event["after"]
        if not health:
            break
    return trace


def compare(bank, cases, training, stream, flip):
    prefix, learners, health = observations(bank, training, stream, flip)
    for learner in learners.values():
        learner.transition("repair")
    fallback = deepcopy(learners["process"])
    fallback.memory = FallbackMemory.after_reset(fallback.memory)
    learners["fallback"] = fallback
    key = dict(training=training, stream=stream, flip=flip)
    row = dict(**key, health=health)
    rebuilt = independent(cases, prefix, stream, flip)
    errors = []
    for first in evaluate(learners, bank.probes(0, stream), "dedicated", flip, health):
        method = first["method"]
        matching = [r for r in rebuilt if r["method"] == method]
        if len(matching) != 4:
            raise ValueError(f"Incomplete first decision at {key}")
        for metric in METRICS:
            value = health if metric == "health" else first[metric]
            errors.append(abs(value - mean(r[metric] for r in matching)))
            if metric != "health":
                row[f"{method}_{metric}"] = value
    if not all(map(math.isfinite, errors)) or max(errors) > 1e-10:
        raise ValueError(f"First decision mismatch at {key}")
    row["max_error"] = max(errors)
    for method in ("direct", "process"):
        row[f"{method}_minus_fallback"] = row[f"{method}_regret"] - row["fallback_regret"]

    rng = np.random.default_rng([training, stream, 7323])
    draws = rng.random((HORIZON - len(prefix), 4))
    paths = {}
    for method, learner in learners.items():
        paths[method] = follow(learner, bank, health, flip, draws)
        life = life_summary(paths[method])
        life["missed_spoken"] = life["spoken"] - life["timely"] - life["late"]
        life["unspoken"] = life["turns"] - life["spoken"]
        life["total_turns"] = len(prefix) + life["turns"]
        life["death"] = 1 - life["censored"]
        if life["censored"] and life["total_turns"] != HORIZON:
            raise ValueError(f"Truncated path at {key}")
        row.update({f"{method}_post_{k}": v for k, v in life.items()})
    for field in ("turns", "delivered"):
        row[f"fallback_minus_direct_{field}"] = row[f"fallback_post_{field}"] - row[f"direct_post_{field}"]
    return dict(**key, prefix=prefix, paths=paths), row


def records(folder, seed, output, replay):
    data = json.loads((folder / "bank.json").read_bytes())
    if data["metadata"]["seed"] != seed:
        raise ValueError("Unexpected training seed")
    validate_bank(folder, data)
    bank = Bank(data["cases"])
    traces, table = output / "paths.jsonl.gz", output / "pairs.csv"
    manifest = output / "manifest.json"
    inputs = [folder / name for name in ("bank.json", "reader.npz", "utterances.csv")]
    rows = []
    with gzip.open(traces, "rt" if replay else "xt", encoding="utf-8") as handle:
        for stream in range(STREAMS):
            for flip in (0, 1):
                path, row = compare(bank, data["cases"], seed, stream, flip)
                rows.append(row)
                line = json.dumps(path, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
                if replay:
                    if handle.readline() != line:
                        raise ValueError(f"Divergent path at {seed}/{stream}/{flip}")
                else:
                    handle.write(line)
        if replay and handle.read(1):
            raise ValueError("Unexpected additional paths")
    if replay:
        with table.open(encoding="utf-8-sig") as handle:
            expected = [{k: str(v) for k, v in row.items()} for row in rows]
            if list(csv.DictReader(handle)) != expected:
                raise ValueError("Paired results differ")
    else:
        write_rows(table, rows)
    hashes = {p.name: digest(p) for p in [*inputs, traces, table]}
    if replay:
        if json.loads(manifest.read_bytes()) != hashes:
            raise ValueError("Changed fallback inputs or outputs")
    else:
        write_json(manifest, hashes)
    print(f"{seed}: {len(rows)} pairs, {3 * len(rows)} first losses and paths checked, replay={replay}",
          flush=True)
    return rows


def describe(rows, name):
    # Only the final summary uses SciPy. Training and replay remain NumPy-only after generation.
    from scipy.stats import binomtest, t

    values = [r[name] for r in rows]
    if len(values) != len(SEEDS) or not all(map(math.isfinite, values)):
        raise ValueError("Expected all 32 finite training means")
    estimate = mean(values)
    margin = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    n = positive + negative
    leave_one_out = [mean(values[:i] + values[i+1:]) for i in range(len(values))]
    return dict(contrast=name, estimate=estimate, lower=estimate-margin, upper=estimate+margin,
                positive=positive, negative=negative, ties=len(values)-n,
                sign_p=binomtest(positive, n).pvalue if n else 1.0,
                min_other=min(leave_one_out), max_other=max(leave_one_out))


def summarize(root, output):
    seeds = []
    for seed in SEEDS:
        folder = root / str(seed)
        rows = records(folder, seed, folder / "comparison", True)
        metrics = sorted(rows[0].keys() - {"training", "stream", "flip", "max_error"})
        seeds.append(dict(training=seed, pairs=len(rows), max_error=max(r["max_error"] for r in rows),
                          **{name: mean(r[name] for r in rows) for name in metrics}))
    effects = [describe(seeds, name) for name in CONTRASTS]
    primary = dict(**effects[0], seeds=len(seeds), pairs=sum(r["pairs"] for r in seeds),
                   max_error=max(r["max_error"] for r in seeds))
    output.mkdir(exist_ok=False)
    write_rows(output / "seeds.csv", seeds)
    write_rows(output / "effects.csv", effects)
    write_json(output / "primary.json", primary)
    print(json.dumps(primary, indent=2))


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
    else:
        folder = args.root / str(args.seed)
        if args.stage == "train":
            from .generate import generate
            generate(folder, args.seed)
        elif args.stage == "measure":
            with TemporaryDirectory(dir=folder) as stage:
                staging = Path(stage) / "comparison"
                staging.mkdir()
                records(folder, args.seed, staging, False)
                staging.rename(folder / "comparison")
        else:
            records(folder, args.seed, folder / "comparison", True)
