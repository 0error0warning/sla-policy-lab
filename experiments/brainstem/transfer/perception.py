"""Secondary tests of explicit versus inferred identity and feedback components."""

import argparse
from copy import copy
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np

from .design import HORIZON, N, ONLINE, STREAMS, VISITS
from .policy import Learner
from .trial import Bank, autonomous, life_summary


def nearest(profiles, opening):
    """The projection and calibration vectors are already unit normalized."""
    return int(np.argmax(profiles @ opening))


def route(bank, tone):
    """Replace only the memory index. The simulator still alternates the true speakers."""
    profiles = np.stack([bank.cases[0, p, tone, ONLINE[0]].cue.social for p in (0, 1)])
    routed = copy(bank)
    routed.cases = {}
    rows = []
    for key, original in bank.cases.items():
        pair, person, style, code = key
        if pair:
            continue
        predicted = nearest(profiles, original.cue.social)
        case = copy(original)
        case.cue = replace(original.cue, person=predicted)
        routed.cases[key] = case
        rows.append(dict(calibration=tone, person=person, tone=style, code=code,
                         held=int(code not in ONLINE), slot=predicted, correct=int(person == predicted)))
    return routed, rows


def attribute(bank, snapshot):
    """Hold the real recipient and candidate texts fixed for every counterfactual."""
    learner = Learner("process", 0, bank.width)
    learner.brain.weights = np.array(snapshot["weights"])
    for key, values in snapshot["memory"].items():
        setattr(learner.memory, key, np.asarray(values))
    cases = bank.probes(0, snapshot["stream"])
    for i, case in enumerate(cases):
        cue, other = case.cue, cases[i ^ 2].cue
        kind = cue.person ^ snapshot["flip"]
        base = learner.decide(cue, 85).probabilities
        swaps = {"text": replace(other, person=cue.person),
                 "memory": replace(cue, person=other.person), "both": other}
        for name, counterfactual in swaps.items():
            swapped = learner.decide(counterfactual, 85).probabilities
            spoken = base[1:] / base[1:].sum()
            alternative = swapped[1:] / swapped[1:].sum()
            yield dict(stream=snapshot["stream"], flip=snapshot["flip"], case=case.index,
                       intervention=name, tv=abs(base - swapped).sum() / 2,
                       spoken_tv=abs(spoken - alternative).sum() / 2,
                       partner_gain=(base - swapped) @ case.rates["dedicated", kind])


def compare(bank, seed, routed, summaries, traces):
    for stream in range(STREAMS):
        rng = np.random.default_rng([seed, stream, 3])
        brain_seed = int(rng.integers(2**31))
        rng.random((2 * (N - 1 + VISITS[-1]), 4))
        draws = rng.random((HORIZON, 4))
        for flip in (0, 1):
            for method in ("direct", "process", "content", "timing"):
                inferred = method in ("direct", "process")
                inputs = routed[stream % 2] if inferred else bank
                trace = autonomous(inputs, method, "dedicated", flip, brain_seed, draws)
                key = dict(training=seed, stream=stream, flip=flip, method=method,
                           slots="inferred" if inferred else "given")
                summaries.append(dict(**key, **life_summary(trace)))
                record = dict(**key, trace=trace)
                line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                if traces.writable():
                    traces.write(line)
                elif traces.readline() != line:
                    raise ValueError(f"Secondary trajectory diverged at {key}")


def run(folder, replay):
    data = json.loads((folder / "bank.json").read_bytes())
    seed, bank = data["metadata"]["seed"], Bank(data["cases"])
    routed, routing = zip(*(route(bank, tone) for tone in (0, 1)))
    listings = [row for group in routing for row in group]
    probes = []
    with gzip.open(folder / "simulation" / "snapshots.jsonl.gz", "rt", encoding="utf-8") as f:
        for snapshot in map(json.loads, f):
            probes.extend(attribute(bank, snapshot))
    summaries = []
    with gzip.open(folder / "extra_paths.jsonl.gz", "rt" if replay else "xt", encoding="utf-8",
                   compresslevel=2) as f:
        compare(bank, seed, routed, summaries, f)
        if replay and f.readline():
            raise ValueError("Unexpected extra paths")
    for name, rows in (("routing", listings), ("attribution", probes), ("extra_lives", summaries)):
        path = folder / f"{name}.csv"
        if replay:
            with path.open(encoding="utf-8") as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in rows]:
                    raise ValueError(f"Replay diverged at {name}")
        else:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f"{seed}: {len(summaries)} extra lives, {len(probes)} identity interventions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder, args.stage == "replay")
