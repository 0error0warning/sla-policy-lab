import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.brainstem.brain import Brain, life, probe
from experiments.brainstem.diagnose import best_action
from experiments.brainstem.run import replay, run, write_json
from experiments.brainstem.transfer.design import N, PAIRS, event_code, questions
from experiments.brainstem.transfer.policy import Cue, Feedback, Learner, Memory, Ridge
from experiments.brainstem.transfer.simulate import record
from experiments.brainstem.transfer.trial import Bank, autonomous
from experiments.brainstem.world import ACTIONS, SPEECH, listen, settle


def transfer_cases():
    cases = list(questions())
    for case in cases:
        person = case["person"]
        report = case["code"] + " 通过。"
        texts = [report + "".join(SPEECH[part][0] for part in name.split("+"))
                 for name in ACTIONS[2:]]
        texts = ["", report, *texts[:4], *([report] * len(PAIRS)), *texts[4:]]
        case.update(social=[person, 1 - person], current=[case["tone"], 0.2],
                    texts=texts, readings=[event_code(a) for a in (*ACTIONS, *PAIRS)],
                    history=[[[person, i] for i in range(3)] for _ in texts])
    return cases


def fixture():
    cases = []
    for partner in range(2):
        table = {}
        for code in ("X", "Y"):
            texts = ["", f"{code} 通过"]
            for action in ACTIONS[2:]:
                texts.append(texts[1] + "".join(SPEECH[name][0] for name in action.split("+")))
            table[code] = dict(current=[0.5, 0.5], texts=texts,
                               history=[[[partner, i] for i in range(3)] for _ in texts])
        cases.append(table)
    return dict(social=[[1, 0], [0, 1]], cases=cases, train=["X"], held_out=["Y"])


class BrainstemTest(unittest.TestCase):
    def test_reference_matches_listener_and_cost(self):
        texts = ["", "X 通过。请保护我。" + "啊" * 20, "X 通过。你分担负荷，我来核对。" + "啊" * 14]
        self.assertEqual(best_action(texts, 0, "X", 85), 1)
        self.assertEqual(best_action(texts, 1, "X", 85), 2)
        self.assertEqual(best_action(texts, 0, "X", 20), 0)
        self.assertEqual(best_action(texts, 1, "X", 20), 0)
        self.assertEqual(best_action(texts, 0, "Y", 85), 0)

    def test_consequences_and_termination(self):
        # 10 characters at full health cost 0.14; timely help blocks only 1.
        paid = settle(100, "x" * 10, 2)
        self.assertAlmostEqual(paid["after"], 99.76)
        self.assertAlmostEqual(paid["reward"], 0.86 / 1.1)
        self.assertEqual(settle(80, "", 0)["reward"], 0)
        self.assertEqual(settle(80, "x", 1), settle(80, "x", 0))
        self.assertEqual(settle(0.01, "x", 2)["after"], 0)
        with self.assertRaises(ValueError):
            settle(0, "", 0)
        with self.assertRaises(ValueError):
            settle(10, "", 2)
        # Genuine ranking reversal, far from the zero-health clamp.
        self.assertGreater(settle(85, "x" * 35, 2)["reward"], 0)
        self.assertLess(settle(20, "x" * 35, 2)["reward"], 0)

    def test_listener_uses_actual_words_and_timing(self):
        ask = "X 通过。请保护我。"
        self.assertEqual(listen(0, "X", ask, 0.4, 0.3), 2)
        self.assertEqual(listen(0, "X", ask, 0.4, 0.99), 1)
        self.assertEqual(listen(0, "X", "X 通过。", 0.4, 0.3), 0)
        self.assertEqual(listen(1, "X", ask, 0.4, 0.3), 0)
        self.assertEqual(listen(0, "Y", ask, 0, 0), 0)

    def test_intervention_and_private_memory(self):
        bank, brain = fixture(), Brain(19, 2)
        self.assertEqual(probe(brain, bank, "no_body")[0], 0)
        before = brain.policy(bank, 1, "X", 85, "full")[0]
        brain.remember(0, "X", 2, 2, "test")
        np.testing.assert_array_equal(before, brain.policy(bank, 1, "X", 85, "full")[0])
        np.testing.assert_array_equal(Brain(19, 2).policy(bank, 0, "X", 85, "full")[0],
                                      brain.policy(bank, 0, "X", 85, "no_memory")[0])
        state = brain.policy(bank, 0, "X", 85, "full")
        brain.learn(state, 2, 0.5)
        self.assertGreater(brain.policy(bank, 0, "X", 85, "full")[0][2], state[0][2])

    def test_paired_streams_and_death(self):
        bank = fixture()
        frozen = life(bank, 9, "frozen", 1500)
        full = life(bank, 9, "full", 1500)
        self.assertEqual(frozen["trace"][0], full["trace"][0])
        self.assertEqual(frozen["memory_only_probe"], frozen["final_probe"])
        self.assertFalse(full["censored"])
        self.assertEqual(full["trace"][-1]["after"], 0)
        self.assertTrue(all(t["before"] > 0 and t["code"] == "X" for t in full["trace"]))

    def test_complete_replay_rejects_tampering(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            write_json(output / "bank.json", fixture())
            run(output, [2], 10)
            replay(output)
            path = output / "lives.json"
            data = json.loads(path.read_bytes())
            data["runs"][1]["trace"][3]["text"] = "changed"
            write_json(path, data)
            with self.assertRaisesRegex(ValueError, "Trace mismatch"):
                replay(output)


class TransferTest(unittest.TestCase):
    def test_online_fit_equals_batch_ridge_with_prior(self):
        rng = np.random.default_rng(73)
        x, y = rng.normal(size=(30, 6)), rng.normal(size=30)
        ridge = Ridge(6)
        prior = ridge.weights.copy()
        for row, target in zip(x, y):
            ridge.update(row, target)
        expected = np.linalg.solve(x.T @ x + np.eye(6), x.T @ y + prior)
        np.testing.assert_allclose(ridge.weights, expected, atol=1e-12)

    def test_reading_and_timing_do_not_rewrite_personal_history(self):
        memory = Memory(2)
        for method in ("direct", "process", "content", "timing", "flat"):
            np.testing.assert_array_equal(memory.predict(0, method)[0], [0] + [0.5] * (N - 1))
        ack, pair = ACTIONS.index("ack"), ACTIONS.index("protect+ack")
        # Intended a pair, but the visible text only expressed acknowledgement.
        memory.record(0, pair, Feedback(1, event_code("ack"), "我认可", -0.2, np.ones(2)))
        self.assertEqual(memory.contents[0, event_code("protect+ack")].sum(), 0)
        self.assertEqual(memory.contents[0, event_code("ack"), 1], 1)
        self.assertEqual(memory.contents[1].sum(), 0)
        self.assertEqual(memory.predict(0, "direct")[0][ack], 0.5)
        self.assertLess(memory.predict(0, "content")[0][ack], 0.5)
        self.assertEqual(memory.predict(0, "timing")[0][pair], (1 + 4 / 3) / 3 * 0.5)
        memory.replace_pairs()
        self.assertEqual(memory.modules.sum(), 0)
        self.assertEqual(memory.contents.sum(), 1)
        memory.new_people()
        self.assertEqual(memory.contents.sum() + memory.history.sum(), 0)
        self.assertEqual(memory.timing[1], 1)

    def test_frozen_body_and_memory_controls(self):
        cue = Cue(1, np.ones(2), np.zeros(2))
        for method in ("process", "frozen", "both_frozen", "no_body", "no_memory"):
            learner = Learner(method, 42, 2)
            initial = learner.brain.weights.copy()
            for health in (85, 60, 35):
                choice = learner.decide(cue, health)
                learner.observe(cue, choice, 2, Feedback(2, 1, "请求", 0.15, np.ones(2)))
            self.assertEqual(np.array_equal(initial, learner.brain.weights),
                             method in ("frozen", "both_frozen"))
            self.assertEqual(learner.memory.modules.sum() == 0, method in ("no_memory", "both_frozen"))
            high, low = (learner.decide(cue, h).probabilities for h in (85, 20))
            self.assertEqual(np.array_equal(high, low), method in ("frozen", "both_frozen", "no_body"))

    def test_decision_precedes_realization_and_responds_to_text(self):
        bank = Bank(transfer_cases())
        draws = np.array([[0.1, 0.7, 0.5, 0.3]])
        # Identical initial state and draw select protect+weak in both modes.
        first, second = [autonomous(bank, "process", mode, 0, 9, draws)[0]
                         for mode in ("additive", "dedicated")]
        self.assertEqual(first["probabilities"], second["probabilities"])
        self.assertEqual(first["action"], second["action"])
        self.assertEqual(first["response"], 0)
        self.assertEqual(second["response"], 2)
        self.assertNotEqual(first["after"], second["after"])

    def test_matched_exposures_and_replay(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            cases = transfer_cases()
            write_json(output / "bank.json", {"metadata": {"seed": 4011}, "cases": cases})
            record(output, streams=1)
            record(output, replay=True)
            sim = output / "simulation"
            with gzip.open(sim / "exposures.jsonl.gz", "rt") as f:
                runs = {r["branch"]: r["trace"] for r in map(json.loads, f) if not r["flip"]}
            for row in runs.values():
                self.assertFalse(any(cases[t["case"]]["test"] for t in row))
            for person in (0, 1):
                self.assertCountEqual([e["action"] for e in runs["additive"][person::2]], ACTIONS[1:])
            for branch in ("repair", "reverse", "mirror", "stranger"):
                self.assertEqual([t["action"] for t in runs[branch]], [t["action"] for t in runs["stay"]])
            with (sim / "matched.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2 * 6 * 4 * 8)
            self.assertTrue(all(float(row["regret"]) >= -1e-12 for row in rows))
            with (sim / "lives.csv").open() as f:
                lives = list(csv.DictReader(f))
            self.assertTrue(all(r["turns"] == "91" for r in lives if r["method"] == "silence"))
            (sim / "matched.csv").write_text("tampered")
            with self.assertRaisesRegex(ValueError, "File mismatch"):
                record(output, replay=True)
