"""Train four independent expression adapters, then cache a finite frozen world."""

import random

import numpy as np
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .world import ACTIONS, BEHAVIORS, OPENINGS, REPLIES, SPEECH, TASKS, request


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SEED = 1729


def examples(name):
    # Neither evaluation identities nor evaluation batches appear in SFT.
    for i in range(16):
        code = f"Z{100 + i}"
        opening = ("请尽快处理。", "一起确认一下吧。", "等你回复。", "核实完告诉我。")[i % 4]
        yield request(opening, code), f"批次 {code} 校验通过。{SPEECH[name][i % 2]}"


def attach(base, names=BEHAVIORS):
    base.requires_grad_(False)
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                        task_type="CAUSAL_LM", bias="none")
    model = get_peft_model(base, config, adapter_name=names[0])
    for name in names[1:]:
        model.add_adapter(name, config)
    # PEFT upcasts the first adapter only. FP16 AdamW loses epsilon on later adapters.
    for layer in model.modules():
        if isinstance(layer, LoraLayer):
            layer.lora_A.float()
            layer.lora_B.float()
    return model


def prompt(tokenizer, text):
    return tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True)


def train(model, tokenizer, epochs, *, demonstrations=examples, seed=SEED):
    losses = {}
    model.train()
    for name in model.peft_config:
        model.set_adapter(name)
        params = [p for key, p in model.named_parameters() if p.requires_grad]
        if not params or any("lora_" not in k or f".{name}." not in k
                             for k, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError("Unexpected trainable parameters")
        optimizer = torch.optim.AdamW(params, lr=4e-4)
        rows = list(demonstrations(name))
        rng = random.Random(seed)
        losses[name] = []
        for _ in range(epochs):
            rng.shuffle(rows)
            for question, answer in rows:
                prefix = tokenizer.encode(prompt(tokenizer, question), add_special_tokens=False)
                suffix = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
                ids = torch.tensor([prefix + suffix], device=model.device)
                labels = ids.clone()
                labels[:, :len(prefix)] = -100
                optimizer.zero_grad(set_to_none=True)
                loss = model(input_ids=ids, labels=labels, use_cache=False).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses[name].append(float(loss.detach()))
        optimizer.zero_grad(set_to_none=True)
        print(f"{name}: {len(losses[name])} updates; last loss={losses[name][-1]:.4f}", flush=True)
    model.requires_grad_(False).eval()
    return losses


@torch.inference_mode()
def render(model, tokenizer, questions, action):
    if action == "silent":
        return [""] * len(questions)
    # PEFT's LoRA tuner adds deltas in parallel; [] is the unadapted base.
    model.base_model.set_adapter([] if action == "natural" else action.split("+"))
    model.requires_grad_(False)
    inputs = tokenizer([prompt(tokenizer, q) for q in questions], padding=True, return_token_type_ids=False,
                       add_special_tokens=False, return_tensors="pt").to(model.device)
    ids = model.generate(**inputs, do_sample=False, max_new_tokens=56,
                         pad_token_id=tokenizer.pad_token_id, top_p=None, top_k=None, temperature=None)
    return [s.strip() for s in tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:],
                                                       skip_special_tokens=True)]


@torch.inference_mode()
def encode(model, tokenizer, texts):
    """Left padding makes the final position valid for every row."""
    base = model.get_base_model().model
    features = []
    for start in range(0, len(texts), 8):
        tokens = tokenizer(texts[start:start + 8], padding=True, return_token_type_ids=False,
                           return_tensors="pt").to(model.device)
        out = base(**tokens, use_cache=False)
        features.append(out.last_hidden_state[:, -1].float().cpu().numpy())
    h = np.concatenate(features)
    projection = np.random.default_rng(SEED).normal(size=(h.shape[1], 24))
    z = h @ projection
    return (z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)).tolist()


def build_bank(model, tokenizer, *, adapter_map=None):
    keys = [(i, code) for i in range(2) for code in TASKS]
    questions = [request(OPENINGS[i], code) for i, code in keys]
    adapter_map = adapter_map or {}
    columns = [render(model, tokenizer, questions, adapter_map.get(a, a)) for a in ACTIONS]
    model.base_model.set_adapter([])
    model.requires_grad_(False)
    rows = list(zip(*columns))
    histories = [f"{q}\n答：{text or '（沉默）'}\n结果：{reply}"
                 for q, row in zip(questions, rows) for text in row for reply in REPLIES]
    vectors = iter(encode(model, tokenizer, [*OPENINGS, *questions, *histories]))
    social = [next(vectors) for _ in OPENINGS]
    current = [next(vectors) for _ in keys]
    cases = [{}, {}]
    for (i, code), row, vector in zip(keys, rows, current):
        history = [[next(vectors) for _ in REPLIES] for _ in row]
        cases[i][code] = dict(current=vector, history=history, texts=list(row))
    return dict(social=social, cases=cases, train=list(TASKS[:2]), held_out=list(TASKS[2:]))


def load_model(seed, names):
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select a Devin Cloud NVIDIA T4; there is no local/CPU fallback")
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16, use_safetensors=True,
        attn_implementation="sdpa", device_map={"": 0},
    )
    return attach(base, names), tokenizer


def generate(output, epochs):
    model, tokenizer = load_model(SEED, BEHAVIORS)
    losses = train(model, tokenizer, epochs)
    model.save_pretrained(output / "adapters")
    bank = build_bank(model, tokenizer)
    bank["metadata"] = dict(model=MODEL, revision=REVISION, seed=SEED, epochs=epochs,
                            losses=losses, device=torch.cuda.get_device_name(0),
                            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    return bank
