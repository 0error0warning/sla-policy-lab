"""Secondary matched tests. Read committed exposures, never modify the main trial."""

import argparse
from copy import copy, deepcopy
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from ..world import ACTIONS, correct, settle
from .design import PAIRS, VISITS, event_code
from .policy import Feedback, Learner, Memory, agreement
from .simulate import digest
from .trial import Bank, evaluate


METHODS = ("direct", "process", "timing", "content")
SWITCH_CONTROLS = dict(intent_only="process", no_history_direct="direct",
                       no_history_process="process")


def learn(learners, lookup, mode, event, health, delayed=False):
    """Transport affects arrival after agreement. New health and history follow that arrival."""
    case = lookup[event["case"]]
    action = ACTIONS.index(event["action"])
    choices = {name: agent.decide(case.cue, health) for name, agent in learners.items()}
    message = case.messages[mode][action]
    if (message.text, message.reading) != (event["text"], event["reading"]):
        raise ValueError("Exposure does not match the recorded utterance")
    response = 1 if delayed and event["response"] == 2 else event["response"]
    outcome = settle(health, message.text, response)
    for name, agent in learners.items():
        reading = event_code(event["action"]) if name == "intent_only" else message.reading
        history = message.history[response]
        if name.startswith("no_history_"):
            history = np.zeros_like(history)
        feedback = Feedback(response, reading, message.text, outcome["reward"], history)
        agent.observe(case.cue, choices[name], action, feedback)
    return outcome["after"]


def prefix_agents(lookup, mode, trace, controls=None):
    methods = {m: m for m in METHODS}
    methods.update(controls or {})
    # Ridge policies are deterministic. The seed is used only by the legacy MLP.
    agents = {name: Learner(method, 0, len(lookup[0].cue.current)) for name, method in methods.items()}
    health = 100.0
    for event in trace:
        health = learn(agents, lookup, mode, event, health)
        if health != event["after"]:
            raise ValueError("Exposure settlement diverged")
    return agents, health


def replacement(lookup, cases, key, trace):
    original, health = prefix_agents(lookup, "additive", trace, SWITCH_CONTROLS)
    for notice in (0, 1):
        learners = deepcopy(original)
        if notice:
            for agent in learners.values():
                agent.transition("repair")
        swapped = deepcopy(learners["process"])
        # Swap the learned response tables only. Keep input, history and brain fixed.
        swapped.memory.contents = swapped.memory.contents[::-1].copy()
        learners["swapped"] = swapped
        for mode in ("additive", "dedicated"):
            for row in evaluate(learners, cases, mode, key["flip"], health):
                yield dict(**key, mode=mode, notice=notice, **row)


def leave_one_pair_out(cases, key, trace):
    """Test transfer to module pairs never operated by this individual."""
    for held in PAIRS:
        memory = Memory(len(cases[0].cue.current))
        for turn, event in enumerate(trace):
            if event["action"] == held:
                continue
            # Only the observed marginal counts affect the four forecasters.
            feedback = Feedback(event["response"], event["reading"], event["text"],
                                event["reward"], np.zeros_like(memory.history[0]))
            memory.record(turn % 2, ACTIONS.index(event["action"]), feedback)
        action = ACTIONS.index(held)
        for method in METHODS:
            errors = []
            for case in cases:
                person = case.cue.person
                actual = case.rates["dedicated", person ^ key["flip"]][action]
                predicted = memory.predict(person, method)[0][action]
                errors.append((predicted - actual) ** 2)
            yield dict(**key, held=held, method=method, forecast_mse=np.mean(errors))


def delay_forecasts(learner, cases, flip, retention):
    """Evaluate stage forecasts on all non-silent alternatives, once per probe."""
    memory = learner.memory
    errors = []
    for case in cases:
        person = case.cue.person
        if learner.method == "process":
            realized = memory.expression / memory.expression.sum(axis=1, keepdims=True)
            predicted = realized @ agreement(memory.contents[person])
        else:
            predicted = agreement(memory.modules[person])
        target = case.rates["dedicated", person ^ flip] / 0.9
        errors.extend((predicted[1:] - target[1:]) ** 2)
    arrival = (memory.timing[2] + 1.5) / (memory.timing[1:].sum() + 2)
    return dict(agree_mse=np.mean(errors), arrival=arrival,
                arrival_mse=(arrival - 0.9 * retention) ** 2)


def transport(lookup, cases, key, prefix, followup):
    original, start = prefix_agents(lookup, "dedicated", prefix)
    rng = np.random.default_rng([key["training"], key["stream"], 601])
    delays = rng.random(len(followup))
    for retention in (1.0, 0.5):
        agents, health = deepcopy(original), start
        probes = [copy(case) for case in cases]
        for case in probes:
            case.rates = {k: v * retention for k, v in case.rates.items()}
        extra_late = 0
        for visits in range(VISITS[-1] + 1):
            if visits in VISITS:
                for row in evaluate(agents, probes, "dedicated", key["flip"], health):
                    learner = agents[row["method"]]
                    stages = dict(agree_mse=None, arrival=None, arrival_mse=None)
                    if learner.method in ("process", "timing"):
                        stages = delay_forecasts(learner, cases, key["flip"], retention)
                    yield dict(**key, retention=retention, visits=visits, health=health,
                               extra_late=extra_late, **row, **stages)
            if visits == VISITS[-1]:
                break
            for offset in (0, 1):
                index = 2 * visits + offset
                event = followup[index]
                delayed = delays[index] >= retention
                extra_late += int(delayed and event["response"] == 2)
                health = learn(agents, lookup, "dedicated", event, health, delayed)
                if not health:
                    return


def response_branches(agents, lookup, event):
    """Change only the observable response. Never update the source learner here."""
    arms = {}
    for response in (0, 1, 2):
        copies = deepcopy(agents)
        observation = dict(event, response=response)
        after = learn(copies, lookup, "dedicated", observation, event["before"])
        arms[response] = copies, after
    missed, late = arms[0], arms[1]
    if missed[1] != late[1] or arms[event["response"]][1] != event["after"]:
        raise ValueError("Unexpected settlement after response intervention")
    for name in agents:
        if not np.array_equal(missed[0][name].brain.weights, late[0][name].brain.weights):
            raise ValueError("Equal physical consequences changed fitted weights")
    return arms


def response_updates(lookup, probes, key, prefix, followup):
    agents, health = prefix_agents(lookup, "dedicated", prefix)
    agents = {name: agents[name] for name in ("direct", "process")}
    for person, event in enumerate(followup[:2]):
        case = lookup[event["case"]]
        if case.cue.person != person or health != event["before"]:
            raise ValueError("Invalid stable branch chronology")
        action = ACTIONS.index(event["action"])
        eligible = correct(event["text"], case.code)
        arms = response_branches(agents, lookup, event) if eligible else {}
        for method, learner in agents.items():
            for target in (person, 1 - person):
                before = learner.memory.predict(target, method)[0][action]
                if target == person and before != event["forecasts"][method]:
                    raise ValueError("Mismatched pre-intervention forecast")
                row = dict(**key, person=person, case=case.index, action=event["action"],
                           actual=event["response"], eligible=int(eligible), method=method,
                           target="same" if target == person else "other", before=before)
                for response, label in enumerate(("missed", "late", "timely")):
                    forecast = probability = None
                    if eligible:
                        copies, after = arms[response]
                        updated = copies[method]
                        forecast = updated.memory.predict(target, method)[0][action]
                        probability = np.mean([updated.decide(p.cue, after).probabilities[action]
                                               for p in probes if p.cue.person == target])
                    row[label] = forecast
                    row["choice_" + label] = probability
                if method == "direct" and row["missed"] != row["late"]:
                    raise ValueError("Direct forecast distinguished two untimely outcomes")
                yield row
        health = learn(agents, lookup, "dedicated", event, health)


def histories(folder):
    sim = folder / "simulation"
    manifest = json.loads((sim / "manifest.json").read_bytes())
    path = sim / "exposures.jsonl.gz"
    if digest(path) != manifest["files"][path.name] or digest(folder / "bank.json") != manifest["bank"]:
        raise ValueError("Modified inputs")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for key, rows in groupby(map(json.loads, f), lambda r: (r["training"], r["stream"], r["flip"])):
            yield dict(zip(("training", "stream", "flip"), key)), {r["branch"]: r["trace"] for r in rows}


def compute(folder):
    bank = Bank(json.loads((folder / "bank.json").read_bytes())["cases"])
    lookup = {case.index: case for case in bank.cases.values()}
    tables = {"replacement": [], "held_pair": [], "transport": [], "response_updates": []}
    for key, data in histories(folder):
        cases = bank.probes(0, key["stream"])
        tables["replacement"].extend(replacement(lookup, cases, key, data["additive"]))
        tables["held_pair"].extend(leave_one_pair_out(cases, key, data["dedicated"]))
        tables["transport"].extend(transport(lookup, cases, key, data["dedicated"], data["stable"]))
        tables["response_updates"].extend(
            response_updates(lookup, cases, key, data["dedicated"], data["stable"]))
    check_controls(folder, tables)
    return tables


def check_controls(folder, tables):
    """Untouched conditions must reproduce the main trial, including the sham's inverse."""
    with (folder / "simulation" / "matched.csv").open(encoding="utf-8") as f:
        primary = {(int(r["stream"]), int(r["flip"]), r["branch"], int(r["visits"]), r["method"]): r
                   for r in csv.DictReader(f) if r["method"] in METHODS}
    for row in tables["replacement"] + tables["transport"]:
        if "retention" in row:
            if row["retention"] != 1:
                continue
            branch = "stable"
        else:
            if row["method"] not in METHODS or row["notice"] != (row["mode"] == "dedicated"):
                continue
            branch = "repair" if row["notice"] else "stay"
        match = primary[row["stream"], row["flip"], branch, row.get("visits", 0), row["method"]]
        for metric in ("regret", "timely", "silent", "forecast_mse"):
            if row[metric] != float(match[metric]):
                raise ValueError(f"{branch} differs on {metric}")


def save_or_verify(folder, tables, replay):
    for name, rows in tables.items():
        path = folder / f"{name}.csv"
        if replay:
            with path.open(encoding="utf-8") as f:
                saved = list(csv.DictReader(f))
            actual = [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
            if saved != actual:
                raise ValueError(f"{name} replay diverged")
        else:
            with path.open("x", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        print(f"{name}: {len(rows)} records checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    save_or_verify(args.folder, compute(args.folder), args.stage == "replay")
