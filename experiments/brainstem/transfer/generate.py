"""Cloud T4 only: train a frozen expression library and build a crossed question bank."""

import argparse
import csv
from hashlib import sha256
from itertools import chain
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
import torch

from ..compare import EPOCHS, JOINT, NAMES, demonstrations
from ..language import MODEL, REVISION, encode, load_model, render, train
from ..run import write_json
from ..world import ACTIONS, BEHAVIORS, REPLIES, correct, heard
from .design import N, PAIRS, TRAINING_SEEDS, event_code, prompted, questions


def require_cloud():
    if (os.environ.get("SLA_DEVIN_CLOUD") != "1" or not torch.cuda.is_available()
            or "T4" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("Requires a Devin Cloud T4 and SLA_DEVIN_CLOUD=1")


def base_only(model):
    model.base_model.set_adapter([])
    model.requires_grad_(False).eval()


@torch.inference_mode()
def text_features(model, tokenizer, texts):
    """Mean-pool the unadapted model on the emitted utterance alone."""
    base_only(model)
    features = []
    for start in range(0, len(texts), 16):
        tokens = tokenizer(texts[start:start + 16], padding=True, return_token_type_ids=False,
                           return_tensors="pt").to(model.device)
        hidden = model.get_base_model().model(**tokens, use_cache=False).last_hidden_state
        pooled = (hidden.float() * tokens.attention_mask.unsqueeze(-1)).sum(dim=1)
        features.append(torch.nn.functional.normalize(pooled).cpu().numpy())
    return np.vstack(features).astype(np.float64)


def fit_reader(model, tokenizer):
    """Use only demonstration labels and neutral reports. No listener or evaluation labels."""
    texts, labels = [], []
    for action in ACTIONS[2:]:
        for _, answer in demonstrations(JOINT.get(action, action)):
            texts.append(answer)
            labels.append([float(name in action.split("+")) for name in BEHAVIORS])
    for _, answer in demonstrations(BEHAVIORS[0]):
        texts.append(answer.split("。", 1)[0] + "。")
        labels.append([0.0] * len(BEHAVIORS))
    x, y = text_features(model, tokenizer, texts), np.asarray(labels)
    centered = x - x.mean(axis=0)
    dual = np.linalg.solve(centered @ centered.T + 0.01 * np.eye(len(x)), y - y.mean(axis=0))
    weights = centered.T @ dual
    return weights, y.mean(axis=0) - x.mean(axis=0) @ weights


def read_texts(model, tokenizer, reader, texts):
    weights, bias = reader
    unique = list(dict.fromkeys(text for text in texts if text))
    readings = {"": 0}
    if unique:
        scores = text_features(model, tokenizer, unique) @ weights + bias
        codes = (scores >= 0.5) @ (1 << np.arange(len(BEHAVIORS)))
        readings.update(zip(unique, codes.tolist()))
    return readings


def history_text(question, text, response):
    return f"{question}\n答：{text or '（沉默）'}\n结果：{REPLIES[response]}"


def language_rows(cases):
    for index, case in enumerate(cases):
        for j, text in enumerate(case["texts"] + case.get("prompted", [])):
            if j == 0:
                continue
            if j < N:
                mode, action = ("shared" if "+" not in ACTIONS[j] else "additive"), ACTIONS[j]
            elif j < N + len(PAIRS):
                mode, action = "dedicated", PAIRS[j - N]
            else:
                mode, action = "prompted", PAIRS[j - N - len(PAIRS)]
            signals = heard(text)
            yield dict(case=index, pair=case["pair"], person=case["person"], tone=case["tone"],
                       test=case["test"], code=case["code"], mode=mode, action=action, text=text,
                       lexical="+".join(sorted(signals)), reading=case["readings"][j],
                       task=int(correct(text, case["code"])),
                       exact=int(signals == (set() if action == "natural" else set(action.split("+")))),
                       read_exact=int(case["readings"][j] == event_code(action)))


def build_cases(model, tokenizer, reader):
    cases = list(questions())
    requests = [case["question"] for case in cases]
    columns = []
    for name in (*ACTIONS, *JOINT.values()):
        replies = []
        for start in range(0, len(requests), 32):
            replies.extend(render(model, tokenizer, requests[start:start + 32], name))
        columns.append(replies)
    for case, texts in zip(cases, zip(*columns)):
        case["texts"] = list(texts)

    external = [case for case in cases if case["test"] and not case["pair"]]
    for action in PAIRS:
        inputs = [prompted(case["question"], action) for case in external]
        for case, text in zip(external, render(model, tokenizer, inputs, "natural")):
            case.setdefault("prompted", []).append(text)
    all_texts = chain.from_iterable(c["texts"] + c.get("prompted", []) for c in cases)
    readings = read_texts(model, tokenizer, reader, all_texts)
    openings = list(dict.fromkeys(case["opening"] for case in cases))
    social = dict(zip(openings, encode(model, tokenizer, openings)))
    histories = [history_text(case["question"], text, r) for case in cases
                 for text in case["texts"] for r in range(len(REPLIES))]
    histories = list(dict.fromkeys(histories))
    vectors = dict(zip(histories, encode(model, tokenizer, histories)))
    for case, current in zip(cases, encode(model, tokenizer, requests)):
        case["readings"] = [readings[t] for t in case["texts"] + case.get("prompted", [])]
        case["current"] = current
        case["social"] = social[case["opening"]]
        case["history"] = [
            [vectors[history_text(case["question"], text, r)] for r in range(len(REPLIES))]
            for text in case["texts"]
        ]
    return cases


def check_adapters(model, folder, *, restore=False):
    hashes = {}
    for name in NAMES:
        path = folder / name / "adapter_model.safetensors"
        saved = load_file(path)
        if restore:
            set_peft_model_state_dict(model, saved, adapter_name=name)
        actual = get_peft_model_state_dict(model, adapter_name=name, save_embedding_layers=False)
        if not saved or saved.keys() != actual.keys():
            raise ValueError(f"Unexpected parameter set for {name}")
        for key, tensor in saved.items():
            if tensor.dtype != torch.float32 or not tensor.isfinite().all() or not torch.equal(
                    actual[key].detach().cpu(), tensor):
                raise ValueError(f"Nonfinite, wrong dtype or different tensor: {name}/{key}")
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    return hashes


def generate(output, seed):
    require_cloud()
    output.mkdir(parents=True, exist_ok=False)
    model, tokenizer = load_model(seed, NAMES)
    for name, parameter in model.named_parameters():
        expected = torch.float32 if "lora_" in name else torch.float16
        if parameter.dtype != expected:
            raise ValueError(f"Unexpected dtype: {name}")
    losses = train(model, tokenizer, EPOCHS, demonstrations=demonstrations, seed=seed)
    if any(len(v) != 24 * EPOCHS or not all(map(math.isfinite, v)) for v in losses.values()):
        raise ValueError("Incomplete or non-finite training")
    model.save_pretrained(output / "adapters", save_embedding_layers=False)
    hashes = check_adapters(model, output / "adapters")
    reader = fit_reader(model, tokenizer)
    np.savez(output / "reader.npz", weights=reader[0], bias=reader[1])
    cases = build_cases(model, tokenizer, reader)
    rows = list(language_rows(cases))
    with (output / "utterances.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(seed=seed, model=MODEL, revision=REVISION, hashes=hashes, losses=losses,
                device=torch.cuda.get_device_name(0), peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                reader_sha256=sha256((output / "reader.npz").read_bytes()).hexdigest(),
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    write_json(output / "bank.json", dict(metadata=meta, cases=cases))
    print(f"{seed}: {len(rows)} utterances, {meta['peak_mib']:.1f} MiB peak allocation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=TRAINING_SEEDS)
    args = parser.parse_args()
    generate(args.output, args.seed)
