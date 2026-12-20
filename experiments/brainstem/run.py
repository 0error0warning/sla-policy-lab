"""Replayable command-line experiment. Only the generate command imports torch."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .brain import ARMS, life
from .world import ACTIONS, correct, heard


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def audit_language(bank, output):
    rows = []
    for partner, cases in enumerate(bank["cases"]):
        for code, entry in cases.items():
            for action, text in zip(ACTIONS[1:], entry["texts"][1:]):
                expected = set() if action == "natural" else set(action.split("+"))
                actual = heard(text)
                rows.append(dict(partner=partner, code=code, action=action, text=text,
                                 detected="+".join(sorted(actual)), exact=actual == expected,
                                 correct=correct(text, code)))
    with (output / "utterances.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(bank, lives, output):
    rows = audit_language(bank, output)
    lines = ["# SLA-Brainstem / synthetic pilot", "",
             "Exact = lexical match, not human judgement. Task = batch ID + pass marker.",
             "All SFT-unseen requests, including those used for online learning.", "",
             "| Adapter | Exact | Task | Both |", "|---|---:|---:|---:|"]
    for action in ACTIONS[1:]:
        group = [r for r in rows if r["action"] == action]
        exact = sum(r["exact"] for r in group)
        task = sum(r["correct"] for r in group)
        both = sum(r["correct"] and r["exact"] for r in group)
        lines.append(f"| {action} | {exact}/{len(group)} | {task} | {both} |")
    lines += ["", "## Paired life runs", "",
              "Turns include the terminal turn. Censored = still alive at the cap. "
              "Probes use held-out codes. TV is sensitivity, not improvement.", "",
              "| Arm | Mean turns | Censored | Timely / turn | Body TV | Partner TV | "
              "Silent low-high | Partner gain | Gain with original weights |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        group = [r for r in lives if r["arm"] == arm]
        turns = mean(r["turns"] for r in group)
        censored = sum(r["censored"] for r in group)
        timely = mean(sum(t["response"] == 2 for t in r["trace"]) / r["turns"] for r in group)
        values = [mean(r["final_probe"][i] for r in group) for i in range(4)]
        values.append(mean(r["memory_only_probe"][3] for r in group))
        lines.append(f"| {arm} | {turns:.1f} | {censored}/{len(group)} | {timely:.3f} | "
                     + " | ".join(f"{x:.5f}" for x in values) + " |")
    lines += ["", "## Matched differences in observed turns (full minus control)", ""]
    by_arm = {arm: {r["seed"]: r["turns"] for r in lives if r["arm"] == arm} for arm in ARMS}
    for arm in ("frozen", "no_memory", "no_body"):
        diffs = [n - by_arm[arm][seed] for seed, n in by_arm["full"].items()]
        lines.append(f"- {arm}: {diffs} (mean {mean(diffs):.2f})")
    lines += ["", "Check utterances.csv before interpreting any policy result. "
              "A detector miss, omitted request, or failed task can all block protection. "
              "A short smoke run is only a pipeline check."]
    text = "\n".join(lines) + "\n"
    (output / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)


def run(output, seeds, horizon):
    path = output / "bank.json"
    bank = json.loads(path.read_bytes())
    runs = [life(bank, seed, arm, horizon) for seed in seeds for arm in ARMS]
    write_json(output / "lives.json", dict(bank_sha256=sha256(path.read_bytes()).hexdigest(),
                                          seeds=seeds, horizon=horizon, runs=runs))
    report(bank, runs, output)


def replay(output):
    raw = (output / "bank.json").read_bytes()
    record = json.loads((output / "lives.json").read_bytes())
    if sha256(raw).hexdigest() != record["bank_sha256"]:
        raise ValueError("Bank mismatch")
    bank = json.loads(raw)
    expected = [life(bank, seed, arm, record["horizon"]) for seed in record["seeds"] for arm in ARMS]
    if record["runs"] != expected:
        raise ValueError("Trace mismatch")
    print(f"Replayed {len(expected)} complete trajectories from frozen texts and features")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("generate", "run", "replay"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "generate":
        from .language import generate

        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "bank.json").exists():
            parser.error("Use a new output directory for each generation")
        bank = generate(args.output, epochs=1 if args.smoke else 3)
        write_json(args.output / "bank.json", bank)
        print({k: v for k, v in bank["metadata"].items() if k != "losses"})
    elif args.stage == "run":
        run(args.output, [41] if args.smoke else list(range(41, 49)), 8 if args.smoke else 180)
    else:
        replay(args.output)


if __name__ == "__main__":
    main()
