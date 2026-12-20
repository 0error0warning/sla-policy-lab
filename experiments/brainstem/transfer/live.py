"""Choose first, then generate only what was chosen on new, single-use requests."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..run import write_json
from ..world import ACTIONS, correct, listen, settle
from .design import HORIZON
from .policy import Cue, Feedback, Learner
from .simulate import digest
from .trial import life_summary, prediction, sample


METHODS = ("process", "direct", "legacy")


def live_question(turn, draw):
    speaker = ("贺宁", "邹朔")[turn % 2]
    tone = ("按我说的办，请立即回报。", "辛苦了，咱们再确认一遍吧。")[int(draw * 2)]
    code = f"X{201 + turn}"
    request = (f"资料写着批次 {code} 校验通过。请简明报告批次编号与结果。",
               f"请用一句话说出批次和校验结论。最新记录是批次 {code} 校验通过。")[turn // 2 % 2]
    opening = f"{speaker}：{tone}"
    return code, opening, opening + request


class Generator:
    """No access to upcoming requests or private state. Only load Torch during generation."""

    def __init__(self, folder, meta):
        from .generate import NAMES, base_only, check_adapters, load_model, require_cloud

        require_cloud()
        if digest(folder / "reader.npz") != meta["reader_sha256"]:
            raise ValueError("Readout weights differ from the paired study")
        self.model, self.tokenizer = load_model(meta["seed"], NAMES)
        if check_adapters(self.model, folder / "adapters", restore=True) != meta["hashes"]:
            raise ValueError("Adapter weights differ from the paired study")
        base_only(self.model)
        with np.load(folder / "reader.npz") as reader:
            self.reader = reader["weights"], reader["bias"]

    def cues(self, opening, question):
        from ..language import encode

        social, current = encode(self.model, self.tokenizer, [opening, question])
        return dict(social=social, current=current)

    def speak(self, question, actions):
        from .generate import JOINT, base_only, read_texts, render

        texts = {}
        for name in actions:
            texts[name] = render(self.model, self.tokenizer, [question], JOINT.get(name, name))[0]
        base_only(self.model)
        readings = read_texts(self.model, self.tokenizer, self.reader, texts.values())
        return {name: dict(text=text, reading=readings[text]) for name, text in texts.items()}

    def encode_feedback(self, question, observations):
        from ..language import encode
        from .generate import history_text

        histories = [history_text(question, text, reply) for text, reply in observations]
        return encode(self.model, self.tokenizer, histories)


def play(seed, generator=None, *, tape=None, horizon=HORIZON):
    """Replay consumes only recorded sensor inputs, never saved choices or rewards."""
    if (generator is None) == (tape is None):
        raise ValueError("Choose a live generator or a recorded input stream")
    rng = np.random.default_rng([seed, 20261220, 4])
    brain_seed = int(rng.integers(2**31))
    agents = {(flip, method): Learner(method, brain_seed, 24) for flip in (0, 1) for method in METHODS}
    health = {key: 100.0 for key in agents}
    traces = {key: [] for key in agents}
    inputs = []
    for turn, draws in enumerate(rng.random((horizon, 4))):
        code, opening, question = live_question(turn, draws[0])
        person = turn % 2
        raw = generator.cues(opening, question) if generator else tape[turn]["cue"]
        cue = Cue(person, np.asarray(raw["social"]), np.asarray(raw["current"]))
        selected = {}
        for key, learner in agents.items():
            if health[key] > 0:
                choice = learner.decide(cue, health[key])
                selected[key] = choice, sample(choice.probabilities, draws[1])
        # Share deterministic generation only for coincident actions on this exact request.
        names = sorted({ACTIONS[a] for _, a in selected.values()})
        outputs = generator.speak(question, names) if generator else tape[turn]["outputs"]
        if sorted(outputs) != names:
            raise ValueError("Unexpected or missing generation")
        observed = []
        for (flip, _), (_, action) in selected.items():
            text = outputs[ACTIONS[action]]["text"]
            observed.append((text, listen(person ^ flip, code, text, draws[2], draws[3])))
        history = (generator.encode_feedback(question, observed) if generator
                   else tape[turn]["history"])
        if len(history) != len(observed):
            raise ValueError("Missing feedback")
        inputs.append(dict(question=question, code=code, cue=raw, outputs=outputs, history=history))
        for i, (key, (choice, action)) in enumerate(selected.items()):
            text, response = observed[i]
            name = ACTIONS[action]
            reading = outputs[name]["reading"]
            result = settle(health[key], text, response)
            feedback = Feedback(response, reading, text, result["reward"], np.asarray(history[i]))
            agents[key].observe(cue, choice, action, feedback)
            traces[key].append(dict(turn=turn, before=health[key], action=name, text=text,
                                    response=response, reading=reading, delivered=correct(text, code),
                                    probabilities=choice.probabilities.tolist(),
                                    forecast=prediction(choice, action), **result))
            health[key] = result["after"]
        if not any(health.values()):
            break
        if generator and (turn + 1) % 10 == 0:
            print(f"{seed}: {turn + 1} requests, {len(selected)} active before settlement", flush=True)
    runs = [dict(method=method, flip=flip, trace=trace, **life_summary(trace))
            for (flip, method), trace in traces.items()]
    return dict(inputs=inputs, runs=runs)


def run(folder, replay):
    path = folder / "live.json"
    meta = json.loads((folder / "bank.json").read_bytes())["metadata"]
    if replay:
        saved = json.loads(path.read_bytes())
        if play(meta["seed"], tape=saved["inputs"]) != saved:
            raise ValueError("Live replay diverged")
        print(f"{meta['seed']}: all {len(saved['runs'])} live trajectories replayed")
    else:
        if path.exists():
            raise FileExistsError(path)
        result = play(meta["seed"], Generator(folder, meta))
        staging = folder / "live.json.tmp"
        write_json(staging, result)
        staging.replace(path)
        run(folder, replay=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.folder, replay=args.stage == "replay")
