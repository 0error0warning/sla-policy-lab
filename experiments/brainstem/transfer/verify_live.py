"""Re-encode the live inputs and batch-generate exactly the actions used in live play."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..world import ACTIONS, correct, listen, settle, willingness
from .design import HORIZON
from .live import Generator, live_question, play


def regenerate(generator, inputs):
    from .generate import JOINT, read_texts, render

    batched = {}
    for action in ACTIONS[1:]:
        turns = [i for i, row in enumerate(inputs) if action in row["outputs"]]
        for start in range(0, len(turns), 32):
            batch = turns[start:start + 32]
            questions = [inputs[i]["question"] for i in batch]
            texts = render(generator.model, generator.tokenizer, questions, JOINT.get(action, action))
            codes = read_texts(generator.model, generator.tokenizer, generator.reader, texts)
            for turn, text in zip(batch, texts, strict=True):
                batched[turn, action] = (text, codes[text], len(batch))
    return batched


def max_distance(original, regenerated):
    left, right = np.asarray(original), np.asarray(regenerated)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Invalid sensory vectors")
    return float(np.linalg.norm(left - right, axis=-1).max())


def compare_turn(seed, turn, row, active, draws, batched):
    """Re-score each actual use, including shared texts sent to different listeners."""
    code = row["code"]
    for action, original in row["outputs"].items():
        if action == "silent":
            continue
        single = original["text"]
        text, reading, size = batched[turn, action]
        same_listener = all(willingness(kind, code, single) == willingness(kind, code, text)
                            for kind in (0, 1))
        changed = 0
        errors = []
        for flip, event in active:
            if event["action"] != action:
                continue
            response = listen(turn % 2 ^ flip, code, text, draws[2], draws[3])
            changed += int(response != event["response"])
            health = settle(event["before"], text, response)["after"]
            errors.append(abs(health - event["after"]))
        yield dict(training=seed, turn=turn, action=action, code=code, batch=size,
                   single=single, batched=text, same_text=int(single == text),
                   same_task=int(correct(single, code) == correct(text, code)),
                   same_reader=int(original["reading"] == reading),
                   same_listener=int(same_listener), uses=len(errors), changed_responses=changed,
                   changed_health=sum(d > 0 for d in errors), max_health_error=max(errors))


def inspect(seed, data, generator, batched):
    rng = np.random.default_rng([seed, 20261220, 4])
    rng.integers(2**31)  # Same initial brain draw as play().
    draws = rng.random((HORIZON, 4))
    vectors, responses = [], []
    for turn, row in enumerate(data["inputs"]):
        _, opening, question = live_question(turn, draws[turn, 0])
        cue = generator.cues(opening, question)
        active = [(run["flip"], run["trace"][turn]) for run in data["runs"] if run["turns"] > turn]
        observed = [(event["text"], event["response"]) for _, event in active]
        history = generator.encode_feedback(question, observed)
        vectors.append(dict(training=seed, turn=turn, active=len(active),
                            social_l2=max_distance(row["cue"]["social"], cue["social"]),
                            current_l2=max_distance(row["cue"]["current"], cue["current"]),
                            history_l2=max_distance(row["history"], history)))
        responses.extend(compare_turn(seed, turn, row, active, draws[turn], batched))
    if (len(responses) != len(batched)
            or sum(r["uses"] for r in responses) != sum(run["spoken"] for run in data["runs"])):
        raise ValueError("Unaccounted live utterance")
    return vectors, responses


def check(folder):
    data = json.loads((folder / "live.json").read_bytes())
    meta = json.loads((folder / "bank.json").read_bytes())["metadata"]
    seed = meta["seed"]
    if play(seed, tape=data["inputs"]) != data:
        raise ValueError("Live replay diverged before re-encoding")
    generator = Generator(folder, meta)
    batched = regenerate(generator, data["inputs"])
    vectors, responses = inspect(seed, data, generator, batched)
    for name, rows in (("live_inputs", vectors), ("live_cache", responses)):
        with (folder / f"{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{seed}: {len(vectors)} requests re-encoded, "
          f"{sum(r['same_text'] for r in responses)}/{len(responses)} exact batched matches, "
          f"{sum(r['changed_responses'] for r in responses)} changed responses")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
