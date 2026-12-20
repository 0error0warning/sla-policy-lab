"""Read-only diagnostics for a completed, replayable language bank."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .brain import ARMS
from .world import ACTIONS, correct, heard, listen, settle, willingness


def best_action(texts, partner, code, health):
    """Privileged one-step reference using true response rates, never used to train."""
    def value(text):
        timely = 0.9 * willingness(partner, code, text)
        missed = settle(health, text, 0)["after"]
        if not timely:
            return missed
        protected = settle(health, text, 2)["after"]
        return missed + timely * (protected - missed)

    return max(range(len(texts)), key=lambda i: value(texts[i]))


def reference_life(bank, seed, horizon, fixed_high):
    # Match life()'s four random draws per turn, including the unused action draw.
    draws = np.random.default_rng(seed + 10000).random((horizon, 4))
    health = 100.0
    for turn, (task, _, agree, timing) in enumerate(draws):
        partner = turn % 2
        code = bank["train"][int(task * len(bank["train"]))]
        texts = bank["cases"][partner][code]["texts"]
        index = best_action(texts, partner, code, 85 if fixed_high else health)
        text = texts[index]
        response = listen(partner, code, text, agree, timing)
        health = settle(health, text, response)["after"]
        if not health:
            return turn + 1, False
    return horizon, True


def diagnose(folder):
    bank = json.loads((folder / "bank.json").read_bytes())
    record = json.loads((folder / "lives.json").read_bytes())
    language = {}
    for index, action in enumerate(ACTIONS[1:], start=1):
        target = set() if action == "natural" else set(action.split("+"))
        texts = [(code, entry["texts"][index]) for cases in bank["cases"]
                 for code, entry in cases.items()]
        language[action] = dict(
            total=len(texts),
            exact=sum(heard(text) == target for _, text in texts),
            task=sum(correct(text, code) for code, text in texts),
            both=sum(correct(text, code) and heard(text) == target for code, text in texts),
        )

    lives = {}
    for arm in ARMS:
        runs = [r for r in record["runs"] if r["arm"] == arm]
        lives[arm] = dict(
            turns=[r["turns"] for r in runs],
            censored=sum(r["censored"] for r in runs),
            timely=mean(sum(t["response"] == 2 for t in r["trace"]) / r["turns"] for r in runs),
            probes=[mean(column) for column in zip(*(r["final_probe"] for r in runs))],
            gain_original_weights=mean(r["memory_only_probe"][3] for r in runs),
        )

    choices = []
    for partner, cases in enumerate(bank["cases"]):
        for code in bank["train"]:
            texts = cases[code]["texts"]
            choices.append(dict(partner=partner, code=code,
                                high=ACTIONS[best_action(texts, partner, code, 85)],
                                low=ACTIONS[best_action(texts, partner, code, 20)],
                                max_timely=0.9 * max(willingness(partner, code, t) for t in texts)))
    for fixed, name in [(True, "fixed_85"), (False, "current_health")]:
        outcomes = [reference_life(bank, seed, record["horizon"], fixed) for seed in record["seeds"]]
        lives[name] = dict(turns=[n for n, _ in outcomes], censored=sum(c for _, c in outcomes))
    return dict(language=language, lives=lives, choices=choices, seeds=record["seeds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.folder), indent=2))
