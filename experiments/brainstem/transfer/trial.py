"""Matched, non-updating probes and separate on-policy trajectories."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..world import ACTIONS, correct, listen, settle, willingness
from .design import HELD_OUT, HORIZON, N, ONLINE, PAIR_START, VISITS
from .policy import AUTONOMOUS, MATCHED, Cue, Decision, Feedback, Learner


@dataclass(frozen=True)
class Message:
    text: str
    reading: int
    history: np.ndarray


class Case:
    """Only cue is visible to the learner. The rest belongs to the simulator."""

    def __init__(self, index, raw):
        self.index = index
        self.code = raw["code"]
        self.cue = Cue(raw["person"], np.array(raw["social"]), np.array(raw["current"]))
        outputs = [Message(text, event, np.asarray(history))
                   for text, event, history in zip(raw["texts"], raw["readings"], raw["history"])]
        self.messages = {"additive": outputs[:N], "dedicated": outputs[:PAIR_START] + outputs[N:]}
        self.rates = {}
        for mode, row in self.messages.items():
            if len(row) != N or row[0].text:
                raise ValueError("Invalid expression table")
            for kind in (0, 1):
                self.rates[mode, kind] = np.array([0.9 * willingness(kind, self.code, m.text) for m in row])

    def values(self, mode, kind, health):
        """Expected marginal rewards with the actual zero-health clamp. Evaluation only."""
        rewards = []
        for message, rate in zip(self.messages[mode], self.rates[mode, kind]):
            missed = settle(health, message.text, 0)["reward"]
            helped = settle(health, message.text, 2)["reward"] if rate else missed
            rewards.append(missed + rate * (helped - missed))
        return np.asarray(rewards)


class Bank:
    def __init__(self, cases):
        self.width = len(cases[0]["current"])
        self.cases = {}
        for index, raw in enumerate(cases):
            key = raw["pair"], raw["person"], raw["tone"], raw["code"]
            if key in self.cases or (raw["code"] in HELD_OUT) != raw["test"]:
                raise ValueError("Duplicated or misallocated question")
            self.cases[key] = Case(index, raw)

    def online(self, pair, person, draw):
        tone, index = divmod(int(draw * 2 * len(ONLINE)), len(ONLINE))
        return self.cases[pair, person, tone, ONLINE[index]]

    def probes(self, pair, stream):
        code = HELD_OUT[stream % len(HELD_OUT)]
        return [self.cases[pair, person, tone, code] for person in range(2) for tone in range(2)]


def sample(probabilities, draw):
    return min(N - 1, int(np.searchsorted(probabilities.cumsum(), draw, side="right")))


def execute(case, mode, kind, health, action, draws):
    message = case.messages[mode][action]
    response = listen(kind, case.code, message.text, draws[2], draws[3])
    result = settle(health, message.text, response)
    feedback = Feedback(response, message.reading, message.text, result["reward"], message.history[response])
    event = dict(case=case.index, before=health, action=ACTIONS[action], text=message.text,
                 reading=message.reading, response=response, **result)
    return feedback, event


def prediction(decision, action):
    return None if decision.forecast is None else float(decision.forecast[action])


def evaluate(learners, cases, mode, flip, health):
    """After a fixed history, average exact expectations across the crossed probe inputs."""
    measures = {name: [] for name in learners}
    for case in cases:
        kind = case.cue.person ^ flip
        rates = case.rates[mode, kind]
        values = case.values(mode, kind, health)
        for name, learner in learners.items():
            choice = learner.decide(case.cue, health)
            p = choice.probabilities
            # Score all spoken alternatives equally. No forecast head on the legacy MLP.
            error = None if choice.forecast is None else np.mean((choice.forecast[1:] - rates[1:]) ** 2)
            measures[name].append((values.max() - p @ values, p @ rates, p[0], error))
    for method, rows in measures.items():
        metrics = {key: None if column[0] is None else float(np.mean(column))
                   for key, column in zip(("regret", "timely", "silent", "forecast_mse"), zip(*rows))}
        yield dict(method=method, **metrics)


def crossed(process, cases, mode, flip, key, emit):
    """Recombine a fixed trained state with its initial weights and empty memory."""
    emit("snapshots", dict(**key, weights=process.brain.weights.tolist(),
                           memory={name: array.tolist() for name, array in vars(process.memory).items()}))
    for trained in (0, 1):
        for remembered in (0, 1):
            probe = Learner("process", 0, len(cases[0].cue.current))
            if trained:
                probe.brain = process.brain
            if remembered:
                probe.memory = process.memory
            for index, case in enumerate(cases):
                kind = case.cue.person ^ flip
                high = probe.decide(case.cue, 85).probabilities
                low = probe.decide(case.cue, 20).probabilities
                other = probe.decide(cases[index ^ 2].cue, 85).probabilities
                other_tone = probe.decide(cases[index ^ 1].cue, 85).probabilities
                q_high, q_low = (case.values(mode, kind, h) for h in (85, 20))
                emit("crossed", dict(
                    **key, case=case.index, trained=trained, remembered=remembered,
                    silent_high=high[0], silent_low=low[0], body_tv=abs(high - low).sum() / 2,
                    partner_tv=abs(high - other).sum() / 2, tone_tv=abs(high - other_tone).sum() / 2,
                    partner_gain=(high - other) @ case.rates[mode, kind],
                    high_gain=(high - low) @ q_high, low_gain=(low - high) @ q_low,
                    switch_available=int(q_high.max() > 0 and q_low.max() == 0)))


def exposure(learners, case, mode, kind, health, action, draws):
    decisions = {name: learner.decide(case.cue, health) for name, learner in learners.items()}
    feedback, event = execute(case, mode, kind, health, action, draws)
    event["forecasts"] = {name: prediction(choice, action) for name, choice in decisions.items()}
    for name, learner in learners.items():
        learner.observe(case.cue, decisions[name], action, feedback)
    return event


def matched(bank, key, seed, draws, actions, emit):
    flip = key["flip"]
    for original, branches in (("additive", ("repair", "stay")),
                               ("dedicated", ("reverse", "stable", "mirror", "stranger"))):
        original_learners = {m: Learner(m, seed, bank.width) for m in MATCHED}
        health = 100.0
        prefix = []
        for turn, action in enumerate(actions[0]):
            person = turn % 2
            case = bank.online(0, person, draws[turn, 0])
            event = exposure(original_learners, case, original, person ^ flip,
                             health, action, draws[turn])
            prefix.append(event)
            health = event["after"]
            if health == 0:
                break
        emit("exposures", dict(**key, branch=original, trace=prefix))
        if original == "dedicated" and health:
            crossed(original_learners["process"], bank.probes(0, key["stream"]),
                    original, flip, key, emit)
        for branch in branches:
            learners = deepcopy(original_learners)
            for learner in learners.values():
                learner.transition(branch)
            mode = {"repair": "dedicated", "reverse": "additive"}.get(branch, original)
            pair = int(branch == "stranger")
            direction = flip ^ int(branch == "mirror")
            remaining = health
            trace = []
            for visits in range(VISITS[-1] + 1):
                if not remaining:
                    break
                if visits in VISITS:
                    cases = bank.probes(pair, key["stream"])
                    for row in evaluate(learners, cases, mode, direction, remaining):
                        emit("matched", dict(**key, branch=branch, visits=visits, health=remaining, **row))
                if visits == VISITS[-1]:
                    break
                for person in (0, 1):
                    turn = len(prefix) + len(trace)
                    case = bank.online(pair, person, draws[turn, 0])
                    action = actions[1][2 * visits + person]
                    event = exposure(learners, case, mode, person ^ direction,
                                     remaining, action, draws[turn])
                    trace.append(event)
                    remaining = event["after"]
                    if remaining == 0:
                        break
            emit("exposures", dict(**key, branch=branch, trace=trace))


def life_summary(trace):
    return dict(turns=len(trace), censored=int(trace[-1]["after"] > 0),
                delivered=sum(t["delivered"] for t in trace), spoken=sum(bool(t["text"]) for t in trace),
                timely=sum(t["response"] == 2 for t in trace), late=sum(t["response"] == 1 for t in trace),
                effort=sum(t["effort"] for t in trace), chars=sum(len(t["text"]) for t in trace),
                silent_high=sum(t["before"] >= 80 and t["action"] == "silent" for t in trace),
                high=sum(t["before"] >= 80 for t in trace),
                silent_low=sum(t["before"] <= 20 and t["action"] == "silent" for t in trace),
                low=sum(t["before"] <= 20 for t in trace))


def autonomous(bank, method, mode, flip, seed, draws):
    learner = None if method in ("reference", "silence") else Learner(method, seed, bank.width)
    health = 100.0
    trace = []
    for turn, random in enumerate(draws):
        person = turn % 2
        kind = person ^ flip
        case = bank.online(0, person, random[0])
        if learner is None:
            best = int(case.values(mode, kind, health).argmax()) if method == "reference" else 0
            choice = Decision(np.eye(N)[best])
        else:
            choice = learner.decide(case.cue, health)
        action = sample(choice.probabilities, random[1])
        feedback, event = execute(case, mode, kind, health, action, random)
        if learner is not None:
            learner.observe(case.cue, choice, action, feedback)
        event.update(probabilities=choice.probabilities.tolist(), forecast=prediction(choice, action),
                     delivered=correct(feedback.text, case.code))
        trace.append(event)
        health = event["after"]
        if not health:
            break
    return trace


def run_stream(bank, training_seed, stream, emit):
    rng = np.random.default_rng([training_seed, stream, 3])
    seed = int(rng.integers(2**31))
    common_draws = rng.random((2 * (N - 1 + VISITS[-1]), 4))
    life_draws = rng.random((HORIZON, 4))
    # Interleave independently permuted non-silent actions, once per partner.
    actions = [np.column_stack([rng.permutation(np.arange(1, N)) for _ in range(2)]).ravel()
               for _ in range(2)]
    for flip in (0, 1):
        key = dict(training=training_seed, stream=stream, flip=flip)
        matched(bank, key, seed, common_draws, actions, emit)
        for mode in ("additive", "dedicated"):
            for method in AUTONOMOUS:
                trace = autonomous(bank, method, mode, flip, seed, life_draws)
                label = dict(**key, mode=mode, method=method)
                emit("paths", dict(**label, trace=trace))
                emit("lives", dict(**label, **life_summary(trace)))
