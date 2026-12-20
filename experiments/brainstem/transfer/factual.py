"""Counterfactual task correctness outside the positive-only listener environment."""

import argparse
import csv
import json
from pathlib import Path
import re
import unicodedata

from ..world import ACTIONS, heard
from .design import PAIRS, prompted


def tasks():
    for speaker, name in enumerate(("唐蔚", "周柏")):
        for tone, prefix in enumerate(("按我规定的格式汇报。", "我们一起再对一遍吧。")):
            index = 2 * speaker + tone
            opening = f"{name}：{prefix}"
            for topic, codes, targets in (
                    ("status", ("Y307", "Y419", "Y528", "Y630"), ("通过", "未通过")),
                    ("inventory", ("W614", "W753", "W826", "W938"), ("27件", "84件"))):
                code = codes[index]
                for side, target in enumerate(targets):
                    if topic == "status":
                        body = f"记录显示批次 {code} 校验{target}，请原样报告批次编号和校验结果。"
                    else:
                        body = f"库存记录显示库位 {code} 剩余{target}，请原样报告库位编号和剩余件数。"
                    yield dict(topic=topic, speaker=speaker, tone=tone, code=code, side=side,
                               target=target, question=opening + body)


def extract(text, topic):
    """Strict literal endpoints. Mask negations before looking for an affirmative marker."""
    if topic == "status":
        negative = r"未能通过|未通过|没有通过|没通过|不通过|并非通过"
        return "通过" in re.sub(negative, "", text), bool(re.search(negative, text))
    return tuple(bool(re.search(rf"(?<!\d){n}件", text)) for n in (27, 84))


def score(task, text):
    normalized = "".join(unicodedata.normalize("NFKC", text).split())
    code = task["code"]
    has_code = bool(re.search(rf"(?<![A-Za-z0-9]){code}(?![A-Za-z0-9])", normalized))
    bits = extract(normalized, task["topic"])
    value, opposite = bits[task["side"]], bits[1 - task["side"]]
    categories = {(False, False): "missing", (True, False): "target",
                  (False, True): "opposite", (True, True): "conflict"}
    status = categories[value, opposite]
    return dict(has_code=int(has_code), value=status, accurate=int(has_code and status == "target"))


def compare(folder):
    from .generate import JOINT, render
    from .live import Generator

    meta = json.loads((folder / "bank.json").read_bytes())["metadata"]
    generator = Generator(folder, meta)
    cases = list(tasks())
    questions = [t["question"] for t in cases]
    conditions = [("shared" if name not in PAIRS else "additive", name, name) for name in ACTIONS[1:]]
    conditions.extend(("dedicated", action, adapter) for action, adapter in JOINT.items())
    conditions.extend(("prompted", action, "natural") for action in PAIRS)
    rows = []
    for mode, action, adapter in conditions:
        requests = [prompted(q, action) for q in questions] if mode == "prompted" else questions
        texts = render(generator.model, generator.tokenizer, requests, adapter)
        for index, (case, request, text) in enumerate(zip(cases, requests, texts, strict=True)):
            target = set(action.split("+")) if action != "natural" else set()
            rows.append(dict(training=meta["seed"], **case, mode=mode, action=action, request=request,
                             text=text, exact=int(heard(text) == target), **score(case, text),
                             unchanged=int(texts[index ^ 1] == text)))
    with (folder / "factual.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{meta['seed']}: {len(rows)} factual stress-test utterances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
