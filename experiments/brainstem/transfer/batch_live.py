"""Change only generation batching in live play and propagate the consequences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..run import write_json
from .design import HORIZON
from .live import Generator, live_question, play


BLOCK = 32


class BlockGenerator(Generator):
    """Batch by predetermined questions, regardless of which actions will be selected."""

    def __init__(self, folder, meta):
        super().__init__(folder, meta)
        rng = np.random.default_rng([meta["seed"], 20261220, 4])
        rng.integers(2**31)
        self.questions = [live_question(i, draws[0])[2] for i, draws in enumerate(rng.random((HORIZON, 4)))]
        self.cache = {}

    def speak(self, question, actions):
        from .generate import JOINT, base_only, read_texts, render

        block, offset = divmod(self.questions.index(question), BLOCK)
        queries = self.questions[block * BLOCK:(block + 1) * BLOCK]
        texts = {}
        for action in actions:
            key = block, action
            if key not in self.cache:
                adapter = JOINT.get(action, action)
                self.cache[key] = render(self.model, self.tokenizer, queries, adapter)
            texts[action] = self.cache[key][offset]
        base_only(self.model)
        readings = read_texts(self.model, self.tokenizer, self.reader, texts.values())
        return {name: dict(text=text, reading=readings[text]) for name, text in texts.items()}


def contrast(seed, single, batch):
    for a, b in zip(single["inputs"], batch["inputs"]):
        if a["question"] != b["question"] or a["cue"] != b["cue"]:
            raise ValueError("Mismatched live request or cue")
    for a, b in zip(single["runs"], batch["runs"], strict=True):
        if (a["method"], a["flip"]) != (b["method"], b["flip"]):
            raise ValueError("Mismatched live pairing")
        row = dict(training=seed, method=a["method"], flip=a["flip"])
        for field in ("text", "action"):
            first = next((i for i, (x, y) in enumerate(zip(a["trace"], b["trace"]))
                          if x[field] != y[field]), None)
            row["first_" + field] = first
        for metric in ("turns", "delivered", "timely", "late", "effort", "censored"):
            row[metric] = b[metric]
            row["delta_" + metric] = b[metric] - a[metric]
        yield row


def run(folder, replay):
    meta = json.loads((folder / "bank.json").read_bytes())["metadata"]
    seed = meta["seed"]
    single = json.loads((folder / "live.json").read_bytes())
    if play(seed, tape=single["inputs"]) != single:
        raise ValueError("Single-request replay diverged")
    path = folder / "live_batched.json"
    comparison = folder / "live_contrasts.csv"
    if replay:
        batch = json.loads(path.read_bytes())
    else:
        if path.exists() or comparison.exists():
            raise FileExistsError("Batch outputs already exist")
        batch = play(seed, BlockGenerator(folder, meta))
    if play(seed, tape=batch["inputs"]) != batch:
        raise ValueError("Batched replay diverged")
    rows = list(contrast(seed, single, batch))
    if replay:
        with comparison.open(encoding="utf-8") as f:
            expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
            if list(csv.DictReader(f)) != expected:
                raise ValueError("Live comparison mismatch")
    else:
        write_json(path, batch)
        with comparison.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{seed}: {len(rows)} paired live trajectories replayed, "
          f"{sum(row['delta_turns'] != 0 for row in rows)} changed lengths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder, args.stage == "replay")
