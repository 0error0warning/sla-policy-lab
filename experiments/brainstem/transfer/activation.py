"""Exploratory frozen-base contrastive activation addition, with a zero-vector check."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..compare import JOINT, demonstrations
from ..language import prompt, render
from ..world import correct, heard
from .design import PAIRS, TRAINING_SEEDS, event_code
from .factual import score, tasks
from .generate import base_only, read_texts
from .live import Generator


def direction(generator, name, block):
    model, tokenizer = generator.model, generator.tokenizer
    pairs = []
    for question, answer in demonstrations(name):
        start = prompt(tokenizer, question)
        neutral = answer.split("。", 1)[0] + "。"
        pairs.extend([start + answer, start + neutral])
    captured = []

    def capture(module, args, output):
        captured.append(output[:, -1, :].float().cpu())

    handle = block.register_forward_hook(capture)
    try:
        for start in range(0, len(pairs), 8):
            batch = tokenizer(pairs[start:start + 8], padding=True, return_token_type_ids=False,
                              add_special_tokens=False, return_tensors="pt").to(model.device)
            model.get_base_model().model(**batch, use_cache=False)
    finally:
        handle.remove()
    features = torch.cat(captured)
    vector = (features[::2] - features[1::2]).mean(dim=0)
    if len(features) != 48 or not torch.isfinite(vector).all() or not vector.norm():
        raise ValueError("Incorrect or degenerate contrast")
    return vector


def steer(generator, block, vector, questions):
    delta = vector.to(generator.model.device, dtype=torch.float16)
    calls = 0

    def add(module, args, output):
        nonlocal calls
        calls += 1
        updated = output.clone()
        updated[:, -1, :] += delta
        return updated

    handle = block.register_forward_hook(add)
    try:
        replies = render(generator.model, generator.tokenizer, questions, "natural")
    finally:
        handle.remove()
    if not 0 < calls <= 56:
        raise ValueError("Expected one steering operation per generation step")
    return replies


def write_table(output, name, rows):
    with (output / name).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def compare(root, output):
    folder = root / str(TRAINING_SEEDS[0])
    bank = json.loads((folder / "bank.json").read_bytes())
    generator = Generator(folder, bank["metadata"])
    base_only(generator.model)
    layers = generator.model.get_base_model().model.layers
    if len(layers) != 28:
        raise ValueError("The prespecified middle layer requires the 28-block Qwen base")
    block = layers[13]
    vectors = {action: direction(generator, JOINT[action], block) for action in PAIRS}
    held = [case for case in bank["cases"] if case["test"] and case["pair"] == 0]
    facts = list(tasks())
    rows, stress = [], []
    for section, cases in (("held", held), ("stress", facts)):
        questions = [c["question"] for c in cases]
        natural = render(generator.model, generator.tokenizer, questions, "natural")
        zero = torch.zeros_like(vectors[PAIRS[0]])
        if steer(generator, block, zero, questions) != natural:
            raise ValueError("Zero steering changed the natural responses")
        for action, vector in vectors.items():
            texts = steer(generator, block, vector, questions)
            readings = read_texts(generator.model, generator.tokenizer, generator.reader, texts)
            for i, (case, text) in enumerate(zip(cases, texts, strict=True)):
                exact = int(heard(text) == set(action.split("+")))
                result = dict(action=action, text=text, natural=natural[i], exact=exact,
                              read_exact=int(readings[text] == event_code(action)))
                if section == "held":
                    rows.append(dict(question=case["question"], code=case["code"], person=case["person"],
                                     tone=case["tone"], **result, task=int(correct(text, case["code"]))))
                else:
                    stress.append(dict(**case, **result, **score(case, text), unchanged=int(texts[i ^ 1] == text)))
    output.mkdir(exist_ok=False)
    np.savez(output / "directions.npz", **{name: vec.numpy() for name, vec in vectors.items()})
    write_table(output, "held.csv", rows)
    write_table(output, "factual.csv", stress)
    print(f"Zero control identical for {len(held) + len(facts)} requests. "
          f"{len(rows)} held and {len(stress)} factual responses with steering.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.root, args.output)
