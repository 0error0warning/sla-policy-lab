"""Check exported trajectories independently of replay. Pool actions only after settlement."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
from itertools import accumulate
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from ..world import ACTIONS, AGE, LOAD, correct, heard, willingness
from .design import HORIZON, N, ONLINE, PAIRS, STREAMS, VISITS, event_code, questions
from .policy import AUTONOMOUS, Feedback, Learner
from .simulate import TABLES, TRACES, digest
from .trial import Bank, life_summary


def validate_bank(folder, data):
    meta = data["metadata"]
    if "T4" not in meta["device"] or len(meta["hashes"]) != 10 or meta["losses"].keys() != meta["hashes"].keys():
        raise ValueError("Unexpected model export")
    for name, expected in meta["hashes"].items():
        weights = folder / "adapters" / name / "adapter_model.safetensors"
        losses = meta["losses"][name]
        if digest(weights) != expected or len(losses) != 72 or not all(map(isfinite, losses)):
            raise ValueError(f"Invalid export {name}")
    if digest(folder / "reader.npz") != meta["reader_sha256"]:
        raise ValueError("Wrong readout")
    expected = list(questions())
    if len(data["cases"]) != len(expected):
        raise ValueError("Incomplete split")
    for case, design in zip(data["cases"], expected):
        if any(case[k] != v for k, v in design.items()):
            raise ValueError("Incorrect question allocation")
        n_prompted = len(PAIRS) if case["test"] and not case["pair"] else 0
        if len(case.get("prompted", [])) != n_prompted or len(case["readings"]) != N + len(PAIRS) + n_prompted:
            raise ValueError("Missing prompted control or reading")
        if len(case["texts"]) != N + len(PAIRS) or len(case["history"]) != len(case["texts"]):
            raise ValueError("Incomplete text or history table")
        for vectors in (case["current"], case["social"], case["history"]):
            if not np.isfinite(vectors).all():
                raise ValueError("Invalid hidden state")
    check_utterances(folder, data["cases"])


def check_utterances(folder, cases):
    """Check text column alignment, including the separate explicit-prompt control."""
    with (folder / "utterances.csv").open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for index, case in enumerate(cases):
            texts = case["texts"] + case.get("prompted", [])
            for column in range(1, len(texts)):
                row = next(reader, None)
                if row is None:
                    raise ValueError("Missing utterance")
                if column < N:
                    name = ACTIONS[column]
                    mode = "additive" if name in PAIRS else "shared"
                else:
                    group, offset = divmod(column - N, len(PAIRS))
                    mode, name = ("dedicated", "prompted")[group], PAIRS[offset]
                text, reading = texts[column], case["readings"][column]
                detected = heard(text)
                target = set() if name == "natural" else set(name.split("+"))
                expected = {key: case[key] for key in ("pair", "person", "tone", "test", "code")}
                expected.update(case=index, action=name, mode=mode, text=text, reading=reading,
                                lexical="+".join(sorted(detected)), task=int(correct(text, case["code"])),
                                exact=int(detected == target), read_exact=int(reading == event_code(name)))
                if row != {key: str(value) for key, value in expected.items()}:
                    raise ValueError(f"Incorrect utterance at case {index}, column {column}")
        if next(reader, None) is not None:
            raise ValueError("Extra utterances")


def verify_event(event, case, health, draws, kind):
    """Account for action, response and health from the original random draws."""
    prob = event["probabilities"]
    if (len(prob) != N or not all(isfinite(p) and p >= 0 for p in prob)
            or not isclose(sum(prob), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("Invalid probabilities")
    selected = min(N - 1, bisect_right(list(accumulate(prob)), draws[1]))
    if ACTIONS[selected] != event["action"]:
        raise ValueError("Selected action differs from draw")
    text = event["text"]
    delivered = correct(text, case.code)
    agreed = draws[2] < willingness(kind, case.code, text)
    response = (2 if draws[3] < 0.9 else 1) if agreed else 0
    if delivered != event["delivered"] or event["response"] != response:
        raise ValueError("Task or response inconsistent")
    effort = (0.05 + 0.009 * len(text)) * (1 + 4 * (1 - health / 100)**2) if text else 0.0
    after = max(0.0, health - (AGE + LOAD * int(response != 2) + effort))
    silent = max(0.0, health - (AGE + LOAD))
    expected = dict(effort=effort, after=after, silent=silent, reward=(after - silent) / (AGE + LOAD))
    if event["after"] >= health or any(
            not isclose(event[k], value, rel_tol=0, abs_tol=1e-12) for k, value in expected.items()):
        raise ValueError("Health accounting failed")


def count_path(path, bank, totals):
    trace, mode, method = path["trace"], path["mode"], path["method"]
    if not 0 < len(trace) <= HORIZON or (trace[-1]["after"] > 0 and len(trace) != HORIZON):
        raise ValueError("Prematurely stopped or oversized trace")
    rng = np.random.default_rng([path["training"], path["stream"], 3])
    rng.integers(2**31)
    rng.random((2 * (N - 1 + VISITS[-1]), 4))
    draws = rng.random((HORIZON, 4))
    health = 100.0
    for i, event in enumerate(trace):
        tone, code_index = divmod(int(draws[i, 0] * 2 * len(ONLINE)), len(ONLINE))
        case = bank.cases[0, i % 2, tone, ONLINE[code_index]]
        action = event["action"]
        message = case.messages[mode][ACTIONS.index(action)]
        if health <= 0 or event["before"] != health or case.cue.person != i % 2:
            raise ValueError("Invalid body continuity or partner order")
        if case.index != event["case"]:
            raise ValueError("Wrong task draw")
        if (event["text"], event["reading"]) != (message.text, message.reading):
            raise ValueError("Action and utterance disagree")
        verify_event(event, case, health, draws[i], i % 2 ^ path["flip"])
        text, response = message.text, event["response"]
        delivered = event["delivered"]
        health = event["after"]
        tally = totals[mode, method, action]
        tally["turns"] += 1
        tally["chars"] += len(text)
        tally["effort"] += event["effort"]
        tally["delivered"] += int(delivered)
        tally["timely"] += int(response == 2)
        tally["late"] += int(response == 1)
        if text:
            intended = set(action.split("+")) if action != "natural" else set()
            exact = heard(text) == intended
            tally["lexical_mismatch"] += int(not exact)
            if not response:
                category = ("task_failed" if not delivered else
                            "mismatch_no_help" if not exact else "exact_no_help")
                tally[category] += 1


def body_over_time(path, bank, lookup):
    """Descriptive probes at fixed autonomous ages. No replay of future feedback."""
    learner = Learner(path["method"], 0, bank.width)
    mode, flip = path["mode"], path["flip"]
    probes = bank.probes(0, path["stream"])
    for i, event in enumerate(path["trace"]):
        if i in (0, 22, 40, 60, 80):
            metrics = []
            for case in probes:
                kind = case.cue.person ^ flip
                high, low = [learner.decide(case.cue, h).probabilities for h in (85, 20)]
                q_high, q_low = [case.values(mode, kind, h) for h in (85, 20)]
                metrics.append((high[0], low[0], (high - low) @ q_high, (low - high) @ q_low,
                                abs(high - low).sum() / 2, int(q_high.max() > 0 and q_low.max() == 0)))
            names = ("silent_high", "silent_low", "high_gain", "low_gain", "body_tv", "switch_available")
            yield dict(training=path["training"], stream=path["stream"], flip=flip,
                       mode=mode, method=path["method"], age=i, **dict(zip(names, np.mean(metrics, axis=0))))
        case = lookup[event["case"]]
        choice = learner.decide(case.cue, event["before"])
        if choice.probabilities.tolist() != event["probabilities"]:
            raise ValueError("Probe modified decisions")
        action = ACTIONS.index(event["action"])
        message = case.messages[mode][action]
        response = event["response"]
        feedback = Feedback(response, message.reading, message.text, event["reward"], message.history[response])
        learner.observe(case.cue, choice, action, feedback)


def audit(folder, verify=False):
    data = json.loads((folder / "bank.json").read_bytes())
    seed = data["metadata"]["seed"]
    validate_bank(folder, data)
    bank = Bank(data["cases"])
    lookup = {case.index: case for case in bank.cases.values()
              if not data["cases"][case.index]["test"] and not data["cases"][case.index]["pair"]}
    sim = folder / "simulation"
    manifest = json.loads((sim / "manifest.json").read_bytes())
    if digest(folder / "bank.json") != manifest["bank"] or manifest["streams"] != STREAMS:
        raise ValueError("Incorrect trial size or inputs")
    expected_files = {f"{name}.csv" for name in TABLES} | {f"{name}.jsonl.gz" for name in TRACES}
    if set(manifest["files"]) != expected_files:
        raise ValueError("Incomplete simulation file inventory")
    for name, expected in manifest["files"].items():
        if digest(sim / name) != expected:
            raise ValueError(f"Changed simulation output {name}")
    available = {(seed, s, f, mode, m) for s in range(STREAMS) for f in (0, 1)
                 for mode in ("dedicated", "additive") for m in AUTONOMOUS}
    totals, probes = defaultdict(Counter), []
    with gzip.open(sim / "paths.jsonl.gz", "rt", encoding="utf-8") as traces, (
            sim / "lives.csv").open(encoding="utf-8") as lives:
        for path, row in zip(map(json.loads, traces), csv.DictReader(lives), strict=True):
            keys = ("training", "stream", "flip", "mode", "method")
            available.remove(tuple(path[k] for k in keys))
            summary = {k: path[k] for k in keys}
            summary.update(life_summary(path["trace"]))
            if {k: str(v) for k, v in summary.items()} != row:
                raise ValueError("Per-life summary differs")
            count_path(path, bank, totals)
            if path["mode"] == "dedicated" and path["method"] in ("process", "direct", "no_body"):
                probes.extend(body_over_time(path, bank, lookup))
    if available:
        raise ValueError("Missing paired lives")
    measures = ("turns", "delivered", "timely", "late", "effort", "chars", "lexical_mismatch",
                "task_failed", "mismatch_no_help", "exact_no_help")
    actions = [dict(training=seed, mode=mode, method=method, action=action,
                    **{k: tally[k] for k in measures}) for (mode, method, action), tally in sorted(totals.items())]
    for name, rows in (("actions", actions), ("body", probes)):
        path = folder / f"{name}.csv"
        if verify:
            with path.open(encoding="utf-8") as f:
                if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in rows]:
                    raise ValueError(f"Audit mismatch in {name}")
        else:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f"{seed}: {sum(r['turns'] for r in actions)} events checked, {len(probes)} body probes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true", help="Compare with existing exports")
    args = parser.parse_args()
    audit(args.folder, args.verify)
