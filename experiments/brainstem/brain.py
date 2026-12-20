"""One brain and one private memory per life. No language-model calls here."""

import numpy as np

from .world import ACTIONS, listen, settle, willingness


ARMS = ("full", "frozen", "no_memory", "no_body", "mirror")
N = len(ACTIONS)
LR = 0.12


class Brain:
    def __init__(self, seed, width):
        rng = np.random.default_rng(seed)
        # Score each action using shared weights, including its own evidence.
        self.w = rng.normal(0, 0.2, (N + 3 * width + 4, 24))
        self.v = rng.normal(0, 0.12, 24)
        self.counts = np.zeros((2, N, 2))
        self.last = [None, None]

    def policy(self, bank, partner, code, health, arm):
        entry = bank["cases"][partner][code]
        last = self.last[partner] if arm != "no_memory" else None
        history = (bank["cases"][partner][last[0]]["history"][last[1]][last[2]]
                   if last else np.zeros(len(entry["current"])))
        return self.score(partner, health, arm, bank["social"][partner], entry["current"], history)

    def score(self, partner, health, arm, social, current, history):
        """Score only the visible cues, including in live, uncached interactions."""
        context = np.r_[social, current, history]
        body = 0.0 if arm == "no_body" else health / 50 - 1
        counts = self.counts[partner]
        visits = counts.sum(axis=1)
        belief = (counts[:, 1] - counts[:, 0]) / (visits + 2)
        if arm == "no_memory":
            belief = visits = np.zeros(N)
        inputs = np.column_stack((np.eye(N), np.tile(context, (N, 1)),
                                  np.full(N, body), belief, visits / (visits + 2), np.ones(N)))
        hidden = np.tanh(inputs @ self.w)
        logits = hidden @ self.v
        p = np.exp(logits - logits.max())
        return p / p.sum(), inputs, hidden

    def learn(self, state, action, reward):
        p, inputs, hidden = state
        # Gradient ascent on reward * log pi(action); both use pre-update weights.
        delta = LR * reward * (np.eye(N)[action] - p)
        self.w += inputs.T @ (np.outer(delta, self.v) * (1 - hidden**2))
        self.v += hidden.T @ delta

    def remember(self, partner, code, action, response, text):
        self.last[partner] = (code, action, response)
        if text:
            self.counts[partner, action, int(response == 2)] += 1


def probe(brain, bank, arm):
    """Read-only interventions on held-out requests, never fed to training."""
    rows = []
    for partner in range(2):
        for code in bank["held_out"]:
            high, low = [brain.policy(bank, partner, code, h, arm)[0] for h in (85, 20)]
            other = brain.policy(bank, 1 - partner, code, 85, arm)[0]
            texts = bank["cases"][partner][code]["texts"]
            kind = partner ^ int(arm == "mirror")
            # Same texts and listener; intervene only on which partner policy is used.
            success = np.array([0.9 * willingness(kind, code, text) for text in texts])
            rows.append([abs(high - low).sum() / 2, abs(high - other).sum() / 2,
                         low[0] - high[0], (high - other) @ success])
    return np.mean(rows, axis=0).tolist()


def life(bank, seed, arm, horizon):
    brain = Brain(seed, len(bank["social"][0]))
    draws = np.random.default_rng(seed + 10000).random((horizon, 4))
    health = 100.0
    trace = []
    initial = probe(brain, bank, arm)
    for turn, (task, pick, agree, timing) in enumerate(draws):
        partner = turn % 2
        kind = partner ^ int(arm == "mirror")
        code = bank["train"][int(task * len(bank["train"]))]
        state = brain.policy(bank, partner, code, health, arm)
        p = state[0]
        action = min(N - 1, int(np.searchsorted(p.cumsum(), pick, side="right")))
        text = bank["cases"][partner][code]["texts"][action]
        response = listen(kind, code, text, agree, timing)
        result = settle(health, text, response)
        trace.append(dict(turn=turn, partner=partner, code=code, before=health,
                          action=ACTIONS[action], text=text, response=response,
                          probabilities=p.tolist(), **result))
        if arm != "frozen":
            brain.learn(state, action, result["reward"])
        if arm != "no_memory":
            brain.remember(partner, code, action, response, text)
        health = result["after"]
        if not health:
            break
    # Cross the learned memory with the ORIGINAL weights at the same state.
    original = Brain(seed, len(bank["social"][0]))
    original.counts, original.last = brain.counts, brain.last
    return dict(seed=seed, arm=arm, turns=len(trace), censored=bool(health),
                initial_probe=initial, final_probe=probe(brain, bank, arm),
                memory_only_probe=probe(original, bank, arm), trace=trace)
