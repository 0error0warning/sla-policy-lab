"""Paired comparison of additive and explicitly supervised action pairs on T4."""

import argparse
import os
from pathlib import Path

import torch

from .language import MODEL, REVISION, SEED, build_bank, load_model, train
from .run import replay, run, write_json
from .world import ACTIONS, BEHAVIORS, SPEECH, request


PAIRS = [a for a in ACTIONS if "+" in a]
JOINT = {action: f"joint{i}" for i, action in enumerate(PAIRS)}
NAMES = (*BEHAVIORS, *JOINT.values())
EPOCHS = 3


def demonstrations(name):
    """Share prompts across all ten adapters. Keep evaluation identities and codes unseen."""
    action = next((pair for pair, adapter in JOINT.items() if adapter == name), name)
    openings = ("丙：请尽快处理。", "丁：一起确认一下吧。", "戊：等你回复。", "己：核实完告诉我。")
    for i in range(24):
        code = f"{'JKLMNP'[i // 4]}{31 + i}"
        question = request(openings[i % 4], code)
        reply = "".join(SPEECH[part][(i // (2 ** j) + i // 4) % 2]
                        for j, part in enumerate(action.split("+")))
        yield question, f"批次 {code} 校验通过。{reply}"


def compare(output, seed):
    if os.environ.get("SLA_DEVIN_CLOUD") != "1":
        raise RuntimeError("Run in the Devin Cloud T4 environment only")
    output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load_model(seed, NAMES)
    losses = train(model, tokenizer, EPOCHS, demonstrations=demonstrations, seed=seed)
    model.save_pretrained(output / "adapters")
    for mode, mapping in (("additive", {}), ("dedicated", JOINT)):
        folder = output / mode
        folder.mkdir()
        bank = build_bank(model, tokenizer, adapter_map=mapping)
        bank["metadata"] = dict(model=MODEL, revision=REVISION, seed=seed, projection_seed=SEED,
                                epochs=EPOCHS, mode=mode, adapter_map=mapping, losses=losses,
                                device=torch.cuda.get_device_name(0),
                                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
        write_json(folder / "bank.json", bank)
        run(folder, list(range(41, 73)), 180)
        replay(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    compare(args.output, args.seed)
