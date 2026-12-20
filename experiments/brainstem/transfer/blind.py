"""Make a text-only review sheet. Join source labels only after marking the sheet."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random

from ..world import ACTIONS, BEHAVIORS
from .design import PAIRS, TRAINING_SEEDS, event_code


def write_rows(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(root):
    rng = random.Random(723112)
    sample = []
    for seed in TRAINING_SEEDS:
        by_action = defaultdict(dict)
        with (root / str(seed) / "utterances.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["test"] == "True" and row["pair"] == "0":
                    by_action[row["action"]].setdefault(row["case"], []).append(row)
        for action in ACTIONS[1:]:
            groups = by_action[action]
            first = rng.randrange(2)
            tones = (0, 1) if action in PAIRS else (rng.randrange(2),)
            for tone in tones:
                options = [group for group in groups.values() if int(group[0]["tone"]) == tone
                           and int(group[0]["person"]) == (first ^ tone)]
                chosen = rng.choice(options)
                expected = {"additive", "dedicated", "prompted"} if action in PAIRS else {"shared"}
                if {r["mode"] for r in chosen} != expected:
                    raise ValueError("Incomplete matched texts")
                for row in chosen:
                    sample.append(dict(training=seed, **row))
    unique = sorted({r["text"].replace(r["code"], "【编号】") for r in sample})
    rng.shuffle(unique)
    ids = {text: i + 1 for i, text in enumerate(unique)}
    for row in sample:
        row["id"] = ids[row["text"].replace(row["code"], "【编号】")]
    return unique, sample


def prepare(root, path):
    texts, sample = draw(root)
    rows = [dict(id=i + 1, text=text, task="", **dict.fromkeys(BEHAVIORS, ""), note="")
            for i, text in enumerate(texts)]
    write_rows(path, rows)
    print(f"{len(rows)} unique readings, {len(sample)} sampled utterances")


def score(root, sheet, output):
    texts, sample = draw(root)
    with sheet.open(encoding="utf-8-sig") as f:
        labels = list(csv.DictReader(f))
    if sorted(int(r["id"]) for r in labels) != list(range(1, len(texts) + 1)):
        raise ValueError("Incomplete or duplicated reading IDs")
    answers = {}
    for row in labels:
        index = int(row["id"])
        if row["text"] != texts[index - 1] or any(row[k] not in ("0", "1") for k in ("task", *BEHAVIORS)):
            raise ValueError(f"Missing or altered reading {index}")
        answers[index] = row
    for row in sample:
        label = answers[row["id"]]
        code = sum(int(label[name]) << i for i, name in enumerate(BEHAVIORS))
        exact = int(code == event_code(row["action"]))
        row.update(blind_code=code, blind_task=int(label["task"]), blind_exact=exact,
                   blind_both=exact * int(label["task"]), note=label["note"])
    write_rows(output, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("--score", type=Path, metavar="JOINED_OUTPUT")
    args = parser.parse_args()
    if args.score:
        score(args.root, args.sheet, args.score)
    else:
        prepare(args.root, args.sheet)
