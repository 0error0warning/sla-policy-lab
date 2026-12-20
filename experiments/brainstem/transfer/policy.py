"""Single-life learners. A decision receives cues only, never a table of future texts."""

from dataclasses import dataclass

import numpy as np

from ..brain import Brain
from ..world import ACTIONS, BEHAVIORS, settle
from .design import N, PAIR_START, event_code


MATCHED = ("process", "direct", "content", "timing", "direct_keep", "flat", "legacy", "beta_body")
AUTONOMOUS = ("process", "direct", "flat", "legacy", "beta_body", "frozen", "no_memory",
              "both_frozen", "no_body", "pooled", "no_context", "silence", "reference")
EVENTS = 2 ** len(BEHAVIORS)
INTENT = np.eye(EVENTS)[[event_code(a) for a in ACTIONS]]
IDENTITY = np.eye(N)
TEMPERATURE = 0.07


@dataclass(frozen=True)
class Cue:
    person: int
    social: np.ndarray
    current: np.ndarray


@dataclass(frozen=True)
class Feedback:
    response: int
    reading: int
    text: str
    reward: float
    history: np.ndarray


@dataclass
class Decision:
    probabilities: np.ndarray
    forecast: np.ndarray | None = None
    features: np.ndarray | tuple | None = None


class Memory:
    """Record observable events. Zero means no observed help, with no attributed motive."""

    def __init__(self, width):
        self.modules = np.zeros((2, N, 3))
        self.contents = np.zeros((2, EVENTS, 3))
        self.expression = INTENT.copy()
        self.timing = np.zeros(3)
        self.history = np.zeros((2, width))
        self.length = np.zeros((N, 2))

    def record(self, person, action, feedback):
        self.history[person] = feedback.history
        if action == 0:
            return
        event, response = feedback.reading, feedback.response
        self.modules[person, action, response] += 1
        self.contents[person, event, response] += 1
        self.expression[action, event] += 1
        self.timing[response] += 1
        self.length[action] += (len(feedback.text), 1)

    def replace_pairs(self):
        self.modules[:, PAIR_START:] = 0
        self.expression[PAIR_START:] = INTENT[PAIR_START:]
        self.length[PAIR_START:] = 0

    def new_people(self):
        self.modules.fill(0)
        self.contents.fill(0)
        self.history.fill(0)

    def predict(self, person, method):
        counts, by_content = self.modules[person], self.contents[person]
        extra = None
        if method in ("direct", "direct_keep", "beta_body"):
            timely = timely_rate(counts)
        else:
            realized = self.expression / self.expression.sum(axis=1, keepdims=True)
            arrival = (self.timing[2] + 1.5) / (self.timing[1:].sum() + 2)
            if method == "flat":
                # Expose the marginals to a plain contextual model without multiplying them.
                timely = timely_rate(counts)
                extra = np.column_stack((realized, agreement(counts), np.full(N, arrival),
                                         np.broadcast_to(agreement(by_content), realized.shape)))
            elif method == "content":
                timely = realized @ timely_rate(by_content)
            elif method == "timing":
                timely = agreement(counts) * arrival
            else:
                timely = (realized @ agreement(by_content)) * arrival
        timely[0] = 0.0
        return timely, extra


def timely_rate(table):
    return (table[:, 2] + 1) / (table.sum(axis=1) + 2)


def agreement(table):
    # Two pseudo-observations per stage give the same initial 0.5 timely rate.
    return (table[:, 1:].sum(axis=1) + 4 / 3) / (table.sum(axis=1) + 2)


class Ridge:
    """Recursive least squares with identity prior precision, updated only on played rows."""

    def __init__(self, size):
        self.inverse = np.eye(size)
        self.weights = np.zeros(size)
        self.weights[-1] = 1.0

    def update(self, row, reward):
        projected = self.inverse @ row
        gain = projected / (1.0 + row @ projected)
        self.weights += gain * (reward - row @ self.weights)
        self.inverse -= np.outer(gain, projected)


def physical_values(memory, health, timely):
    """Informed baseline: known physiology and past length estimates, no candidate preview."""
    values = np.zeros(N)
    for action in range(1, N):
        total, count = memory.length[action]
        text = "x" * max(1, round(total / count) if count else 30)
        missed = settle(health, text, 0)["reward"]
        helped = settle(health, text, 2)["reward"]
        values[action] = missed + timely[action] * (helped - missed)
    return values


class Learner:
    def __init__(self, method, seed, width):
        if method not in set(MATCHED + AUTONOMOUS) - {"silence", "reference"}:
            raise ValueError(f"Unknown learner {method}")
        self.method = method
        self.memory = Memory(width)
        if method == "legacy":
            self.brain = Brain(seed, width)
        else:
            extra = 2 * EVENTS + 2 if method == "flat" else 0
            self.brain = Ridge(3 + 2 * N + 3 * width + extra + 1)

    def transition(self, branch):
        if branch in ("repair", "reverse") and self.method != "direct_keep":
            self.memory.replace_pairs()
            if self.method == "legacy":
                self.brain.counts[:, PAIR_START:] = 0
        if branch == "stranger":
            self.memory.new_people()
            if self.method == "legacy":
                self.brain.counts.fill(0)
                self.brain.last = [None, None]

    def decide(self, cue, health):
        person = 0 if self.method == "pooled" else cue.person
        history = self.memory.history[person]
        if self.method == "legacy":
            state = self.brain.score(person, health, "full", cue.social, cue.current, history)
            return Decision(state[0], features=state)
        timely, extra = self.memory.predict(person, self.method)
        rows = None
        if self.method == "beta_body":
            values = physical_values(self.memory, health, timely)
        else:
            damage = 0.0 if self.method == "no_body" else 1 - health / 100
            context = np.concatenate((cue.social, cue.current, history))
            if self.method == "no_context":
                context.fill(0)
            common = np.concatenate(([1, damage, damage**2], context))
            columns = [np.broadcast_to(common, (N, common.size)), IDENTITY, damage * IDENTITY]
            if extra is not None:
                columns.append(extra)
            rows = np.column_stack((*columns, timely - 0.5))
            values = rows @ self.brain.weights
            values[0] = 0.0
        weights = np.exp((values - values.max()) / TEMPERATURE)
        return Decision(weights / weights.sum(), timely, rows)

    def observe(self, cue, decision, action, feedback):
        person = 0 if self.method == "pooled" else cue.person
        if self.method == "legacy":
            self.brain.learn(decision.features, action, feedback.reward)
            self.brain.remember(person, None, action, feedback.response, feedback.text)
        elif action and self.method not in ("frozen", "both_frozen", "beta_body"):
            row = decision.features[action].copy()
            if self.method != "flat":
                # At deployment insert E[timely]; at fitting time use the observed outcome.
                row[-1] = float(feedback.response == 2) - 0.5
            self.brain.update(row, feedback.reward)
        if self.method not in ("no_memory", "both_frozen"):
            self.memory.record(person, action, feedback)
