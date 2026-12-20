import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.brainstem.brain import Brain, life, probe
from experiments.brainstem.diagnose import best_action
from experiments.brainstem.run import replay, run, write_json
from experiments.brainstem.world import ACTIONS, SPEECH, listen, settle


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
