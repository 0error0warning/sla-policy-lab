"""Join masked text decisions to labels and actual listener events after inference."""

import argparse
import csv
import json
import math
from pathlib import Path

from ..world import BEHAVIORS, heard
from .blind import draw, write_rows
from .design import TRAINING_SEEDS, event_code
from .second_reader import CONTROLS, CRITERIA, MODEL, REVISION, decision, live_rows, mask, sheet_rows
from .simulate import digest


def scored_rows(root):
    folder = root / "second-reader"
    path = folder / "scores.csv"
    metadata = json.loads((folder / "metadata.json").read_bytes())
    if (metadata["model"] != MODEL or metadata["revision"] != REVISION
            or metadata["sheet_sha256"] != digest(root / "reader-sheet.csv")
            or metadata["scores_sha256"] != digest(path)):
        raise ValueError("Reader inputs, model or scores changed")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if metadata["texts"] != len(rows):
        raise ValueError("Reader coverage mismatch")
    scores = {}
    for label, expected in zip(rows, sheet_rows(root), strict=True):
        if label["text"] != expected["text"] or label["id"] != str(expected["id"]):
            raise ValueError("Reconstructed reader sheet differs from scored text")
        for key in CRITERIA:
            margins = [float(label[key + suffix]) for suffix in ("_forward", "_reverse")]
            bit, unstable = decision(*margins)
            if (not all(map(math.isfinite, margins)) or label[key] != str(bit)
                    or label[key + "_unstable"] != str(unstable)):
                raise ValueError("Invalid reader margins or decision")
        scores[label["text"]] = label
    return scores


def controls(scores):
    for key, pairs in CONTROLS.items():
        for pair, texts in enumerate(pairs):
            for expected, text in zip((1, 0), texts, strict=True):
                row = scores[text]
                yield dict(criterion=key, pair=pair, id=row["id"], text=text, expected=expected,
                           actual=row[key], correct=int(int(row[key]) == expected),
                           unstable=row[key + "_unstable"])


def agreement(first, second):
    """Unweighted agreement over unique texts, with first reader on the rows."""
    pairs = list(zip(first, second, strict=True))
    if not pairs or any(x not in (0, 1) for pair in pairs for x in pair):
        raise ValueError("Expected paired binary ratings")
    n = len(pairs)
    n00, n01, n10, n11 = (pairs.count(pair) for pair in ((0, 0), (0, 1), (1, 0), (1, 1)))
    same = n00 + n11
    chance = ((n11 + n10) * (n11 + n01) + (n00 + n01) * (n00 + n10)) / n**2
    kappa = (same / n - chance) / (1 - chance) if chance < 1 else None
    return dict(n=n, n00=n00, n01=n01, n10=n10, n11=n11, same=same, rate=same / n, kappa=kappa)


def compare_readers(root, scores):
    texts, sample = draw(root)
    with (root / "rated.csv").open(encoding="utf-8-sig") as f:
        ratings = sorted(csv.DictReader(f), key=lambda r: int(r["id"]))
    paired = []
    for i, (first, text) in enumerate(zip(ratings, texts, strict=True), 1):
        if int(first["id"]) != i or first["text"] != text:
            raise ValueError("Mismatched first-reader text")
        second = scores[text]
        row = dict(id=i, reader_id=second["id"], text=text)
        disagreements = []
        for key in CRITERIA:
            row["first_" + key] = int(first[key])
            row["second_" + key] = int(second[key])
            if first[key] != second[key]:
                disagreements.append(key)
        row["disagreements"] = "+".join(disagreements)
        row["all_same"] = int(not disagreements)
        paired.append(row)
    summary = []
    for key in CRITERIA:
        counts = agreement([r["first_" + key] for r in paired], [r["second_" + key] for r in paired])
        unstable = sum(int(scores[text][key + "_unstable"]) for text in texts)
        summary.append(dict(criterion=key, **counts, unstable=unstable))
    for row in sample:
        label = paired[row["id"] - 1]
        row["first_task"] = label["first_task"]
        row["first_code"] = sum(label["first_" + key] << i for i, key in enumerate(BEHAVIORS))
    return paired, summary, sample


def annotate(rows, scores):
    for original in rows:
        row = original.copy()
        text = row["text"]
        target = event_code(row["action"])
        label = scores[mask(text, row["code"])]
        reader_code = sum(int(label[key]) << i for i, key in enumerate(BEHAVIORS))
        row.update(reader_id=label["id"], target_code=target, second_code=reader_code,
                   second_task=int(label["task"]), second_exact=int(reader_code == target),
                   second_both=int(label["task"]) * int(reader_code == target),
                   order_sensitive=int(any(int(label[k + "_unstable"]) for k in CRITERIA)))
        if "first_code" in row:
            row["first_both"] = row["first_task"] * int(row["first_code"] == target)
            row["joint_both"] = row["first_both"] * row["second_both"]
        if "response" in row:
            row["lexical"] = "+".join(sorted(heard(text)))
            row["read_exact"] = int(row["reading"] == target)
        yield row


def all_replies(root):
    for seed in TRAINING_SEEDS:
        with (root / str(seed) / "utterances.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                yield dict(training=seed, **row)


def audit(root, output):
    scores = scored_rows(root)
    paired, summary, sample = compare_readers(root, scores)
    tables = dict(controls=list(controls(scores)), unique=paired, agreement=summary,
                  sample=list(annotate(sample, scores)),
                  language=list(annotate(all_replies(root), scores)),
                  live=list(annotate(live_rows(root), scores)))
    output.mkdir(exist_ok=False)
    for name, rows in tables.items():
        write_rows(output / f"{name}.csv", rows)
    print(f"{len(paired)} distinct texts, {sum(r['all_same'] for r in paired)} agree on all five bits")
    print(f"{sum(r['correct'] for r in tables['controls'])}/{len(tables['controls'])} control answers correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
