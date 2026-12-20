"""Check restored, single-request T4 generation against batched texts on identical inputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..world import ACTIONS, correct, willingness
from .design import HELD_OUT, ONLINE, PAIRS, TRAINING_SEEDS
from .generate import JOINT, read_texts, render
from .live import Generator


def check(folder):
    data = json.loads((folder / "bank.json").read_bytes())
    seed = data["metadata"]["seed"]
    index = TRAINING_SEEDS.index(seed)
    generator = Generator(folder, data["metadata"])
    rows = []
    for test, codes in enumerate((ONLINE, HELD_OUT)):
        code = codes[index % len(codes)]
        person = index % 2 ^ test
        tone = (index // 2) % 2 ^ test
        case_id, case = next((i, c) for i, c in enumerate(data["cases"])
                             if (c["pair"], c["person"], c["tone"], c["code"]) == (0, person, tone, code))
        cue = generator.cues(case["opening"], case["question"])
        delta = max(np.linalg.norm(np.subtract(case[key], cue[key])) for key in cue)
        for j, adapter in enumerate((*ACTIONS, *JOINT.values())):
            if not j:
                continue
            name = (*ACTIONS, *PAIRS)[j]
            mode = "dedicated" if adapter != name else "additive" if name in PAIRS else "shared"
            original = case["texts"][j]
            text = render(generator.model, generator.tokenizer, [case["question"]], adapter)[0]
            reading = read_texts(generator.model, generator.tokenizer, generator.reader, [text])[text]
            same_listener = all(willingness(kind, code, original) == willingness(kind, code, text)
                                for kind in (0, 1))
            rows.append(dict(training=seed, case=case_id, test=test, action=name, mode=mode,
                             batched=original, single=text, same_text=int(original == text),
                             same_reader=int(case["readings"][j] == reading),
                             same_listener=int(same_listener),
                             same_task=int(correct(original, code) == correct(text, code)),
                             length_delta=len(text) - len(original), max_cue_l2=delta))
    with (folder / "cache.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{seed}: {sum(r['same_text'] for r in rows)}/{len(rows)} exact single-request matches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
