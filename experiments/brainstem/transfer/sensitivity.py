"""Revalue the first decision under alternative text-only listeners, without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..world import ACTIONS, BEHAVIORS, correct, heard, settle, willingness
from .blind import write_rows
from .design import STREAMS, TRAINING_SEEDS
from .diagnostics import histories, prefix_agents
from .paired import paired_seed
from .reader_audit import scored_rows
from .second_reader import mask
from .trial import Bank


def listener(kind, signals, exclusive):
    ask, extra = (("protect", "weak"), ("trade", "ack"))[kind]
    requests = signals & {"protect", "trade"}
    if ask not in requests or (exclusive and len(requests) > 1):
        return 0.05
    return 0.95 if extra in signals else 0.78


def rates(kind, code, text, scores):
    if not correct(text, code):
        return dict(original=0.0, inclusive=0.0, second=0.0)
    lexical = heard(text)
    label = scores[mask(text, code)]
    alternate = {key for key in BEHAVIORS if label[key] == "1"}
    original = willingness(kind, code, text)
    if listener(kind, lexical, exclusive=True) != original:
        raise ValueError("Original lexical listener differs")
    return dict(original=0.9 * original, inclusive=0.9 * listener(kind, lexical, exclusive=False),
                second=0.9 * listener(kind, alternate, exclusive=True))


def choices(bank, key, agents, health, scores):
    for case in bank.probes(0, key["stream"]):
        kind = case.cue.person ^ key["flip"]
        policies = {m: agents[m].decide(case.cue, health).probabilities for m in ("direct", "process")}
        for i, message in enumerate(case.messages["dedicated"]):
            row = dict(**key, person=case.cue.person, case=case.index, action=ACTIONS[i],
                       text=message.text, health=health, direct=policies["direct"][i],
                       process=policies["process"][i])
            missed = settle(health, message.text, 0)
            helped = settle(health, message.text, 2) if message.text else missed
            row["effort"] = missed["effort"]
            for rule, timely in rates(kind, case.code, message.text, scores).items():
                row["timely_" + rule] = timely
                row["q_" + rule] = missed["reward"] + timely * (helped["reward"] - missed["reward"])
            yield row


def allocations(root, scores):
    for seed in TRAINING_SEEDS:
        folder = root / str(seed)
        bank = Bank(json.loads((folder / "bank.json").read_bytes())["cases"])
        lookup = {case.index: case for case in bank.cases.values()}
        for key, branches in histories(folder):
            agents, health = prefix_agents(lookup, "additive", branches["additive"])
            for learner in agents.values():
                learner.transition("repair")
            yield from choices(bank, key, agents, health, scores)


def summarize(root, output):
    import pandas as pd

    data = pd.DataFrame(allocations(root, scored_rows(root)))
    pair = ["training", "stream", "flip"]
    question = [*pair, "case"]
    if (data.duplicated([*question, "action"]).any()
            or len(data) != len(TRAINING_SEEDS) * STREAMS * 2 * 4 * len(ACTIONS)
            or not data.groupby(pair).case.nunique().eq(4).all()
            or not data.groupby(question).size().eq(len(ACTIONS)).all()):
        raise ValueError("Incomplete sensitivity probes")
    probabilities = ["direct", "process"]
    if ((data[probabilities] < 0).any().any()
            or not np.isfinite(data.select_dtypes(include="number")).all().all()
            or not np.allclose(data.groupby(question)[probabilities].sum(), 1.0, atol=1e-12, rtol=0)):
        raise ValueError("Invalid policy probability")
    original = pd.DataFrame(row for seed in TRAINING_SEEDS for row in paired_seed(root / str(seed), seed))
    expected = original.set_index(pair).sort_index()
    data["shift"] = data.process - data.direct
    summaries, effects = [], []
    for rule in ("original", "inclusive", "second"):
        q = data["q_" + rule]
        best = data.groupby(question)["q_" + rule].transform("max")
        loss = data[probabilities].multiply(best - q, axis=0)
        means = loss.groupby([data[k] for k in question]).sum().groupby(pair).mean()
        means["delta"] = means.direct - means.process
        data["contribution_" + rule] = data["shift"] * q
        total = data.groupby(pair)["contribution_" + rule].sum() / 4
        if not np.allclose(total, means.delta, atol=1e-12, rtol=0):
            raise ValueError("Action contributions did not recover the paired difference")
        if rule == "original" and (not expected.index.equals(means.index)
                                   or not np.allclose(means, expected[means.columns], atol=1e-10, rtol=0)):
            raise ValueError("Sensitivity baseline failed to recover primary results")
        by_seed = means.groupby("training").mean()
        by_seed["other_seven"] = (by_seed.delta.sum() - by_seed.delta) / (len(by_seed) - 1)
        for seed, row in by_seed.iterrows():
            effects.append(dict(rule=rule, training=seed, **row.to_dict()))
        summaries.append(dict(rule=rule, direct=by_seed.direct.mean(), process=by_seed.process.mean(),
                              delta=by_seed.delta.mean(), positive=int((by_seed.delta > 0).sum()),
                              negative=int((by_seed.delta < 0).sum()), min_other=by_seed.other_seven.min(),
                              max_other=by_seed.other_seven.max()))
    output.mkdir(exist_ok=False)
    data.to_csv(output / "allocations.csv.gz", encoding="utf-8-sig", index=False,
                compression=dict(method="gzip", mtime=0))
    metrics = ["direct", "process", "shift", "effort", "timely_original", "q_original",
               "contribution_original", "contribution_inclusive", "contribution_second"]
    by_action = data.groupby(["training", "action"])[metrics].mean()
    by_action.to_csv(output / "actions_by_seed.csv", encoding="utf-8-sig")
    by_action.groupby("action").mean().to_csv(output / "actions.csv", encoding="utf-8-sig")
    write_rows(output / "effects_by_seed.csv", effects)
    write_rows(output / "effects.csv", summaries)
    print(f"{len(means)} original pairs reproduced, {len(data)} candidate allocations evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.output)
