import csv
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.brainstem.brain import Brain, life, probe
from experiments.brainstem.diagnose import best_action
from experiments.brainstem.run import replay, run, write_json
from experiments.brainstem.transfer.audit import count_path
from experiments.brainstem.transfer.batch_live import contrast
from experiments.brainstem.transfer.design import N, PAIRS, event_code, questions
from experiments.brainstem.transfer.diagnostics import compute
from experiments.brainstem.transfer.factual import score, tasks
from experiments.brainstem.transfer.fallback import FallbackMemory, compare
from experiments.brainstem.transfer.live import play
from experiments.brainstem.transfer.paired import interval
from experiments.brainstem.transfer.perception import route
from experiments.brainstem.transfer.policy import Cue, Feedback, Learner, Memory, Ridge
from experiments.brainstem.transfer.reader_audit import agreement, annotate
from experiments.brainstem.transfer.replication import SEEDS, paired_effect
from experiments.brainstem.transfer.second_reader import CRITERIA, decision, mask, read_sheet
from experiments.brainstem.transfer.sensitivity import rates
from experiments.brainstem.transfer.simulate import record
from experiments.brainstem.transfer.trial import Bank, autonomous
from experiments.brainstem.transfer.verify_live import inspect
from experiments.brainstem.transfer.verify_primary import reconstruct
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
    def test_fallback_requires_both_missing_partner_evidence_and_untried_module(self):
        memory = Memory(2)
        target, other = (ACTIONS.index(pair) for pair in PAIRS[:2])
        observed = Feedback(2, event_code(PAIRS[0]), "first", 0.5, np.zeros(2))
        memory.record(0, 1, observed)
        memory.replace_pairs()
        changed = FallbackMemory.after_reset(memory)
        for person in (0, 1):
            np.testing.assert_array_equal(changed.predict(person, "timing")[0],
                                          memory.predict(person, "timing")[0])
            original = memory.predict(person, "process")[0]
            neutral = changed.predict(person, "process")[0]
            np.testing.assert_array_equal(original[:target], neutral[:target])
            self.assertAlmostEqual(neutral[target], original[target] if person == 0 else 0.5)
            self.assertNotEqual(original[other], 0.5)
            self.assertEqual(neutral[other], 0.5)
        changed.record(1, other, observed)
        self.assertEqual(memory.expression[other].sum(), 1)
        self.assertNotEqual(changed.predict(0, "process")[0][other], 0.5)

    def test_fallback_pairs_are_checked_against_batch_fits_and_replay(self):
        cases = transfer_cases()
        for case in cases:
            case["readings"][N - len(PAIRS):N] = [0] * len(PAIRS)
        bank = Bank(cases)
        first = compare(bank, cases, 4011, 0, 0)
        self.assertEqual(first, compare(bank, cases, 4011, 0, 0))
        trace, metrics = first
        self.assertLess(metrics["max_error"], 1e-10)
        self.assertEqual(len(trace["prefix"]), 22)
        self.assertEqual(set(trace["paths"]), {"direct", "process", "fallback"})
        for method, path in trace["paths"].items():
            self.assertEqual(path[0]["before"], metrics["health"])
            self.assertEqual(metrics[method + "_post_total_turns"], len(path) + 22)
            self.assertEqual(metrics[method + "_post_death"], int(path[-1]["after"] == 0))
        self.assertAlmostEqual(metrics["direct_minus_fallback"],
                               metrics["direct_regret"] - metrics["fallback_regret"])

    def test_reset_interaction_recovers_four_losses_from_one_exposure(self):
        cases = transfer_cases()
        bank = Bank(cases)
        results = []
        for flip in (0, 1):
            prefix, row = paired_effect(bank, cases, SEEDS[0], 0, flip)
            self.assertLess(row["max_error"], 1e-10)
            self.assertAlmostEqual(row["interaction"], row["delta_keep"] - row["delta_reset"])
            self.assertAlmostEqual(row["interaction"], row["process_cost"] - row["direct_cost"])
            self.assertEqual(len(prefix["trace"]), 2 * (N - 1))
            results.append([(e["case"], e["action"]) for e in prefix["trace"]])
        self.assertEqual(*results)

    def test_alternative_listeners_keep_task_gate_and_separate_conflicting_requests(self):
        text = "S52 通过。请帮我挡住冲击。你替我分担负荷，我来复核。"
        labels = {mask(text, "S52"): dict(protect="1", trade="0", ack="0", weak="1")}
        actual = rates(0, "S52", text, labels)
        self.assertAlmostEqual(actual["original"], 0.05 * 0.9)
        self.assertAlmostEqual(actual["inclusive"], 0.78 * 0.9)
        self.assertAlmostEqual(actual["second"], 0.95 * 0.9)
        self.assertAlmostEqual(rates(1, "S52", text, labels)["second"], 0.05 * 0.9)
        self.assertFalse(any(rates(0, "T64", text, labels).values()))
        self.assertFalse(any(rates(0, "S52", "", labels).values()))

    def test_blind_sheet_rejects_source_columns_and_duplicate_texts(self):
        with TemporaryDirectory() as folder:
            sheet = Path(folder) / "sheet.csv"
            for invalid in ("id,text,action\n1,a,trade\n", "id,text\n1,a,trade\n",
                            "id,text\n1,a\n2,a\n", "id,text\n1,a\n1,b\n"):
                sheet.write_text(invalid, encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_sheet(sheet)
            sheet.write_text("id,text\n1,示例\n", encoding="utf-8-sig")
            self.assertEqual(read_sheet(sheet), [{"id": "1", "text": "示例"}])

    def test_counterbalanced_reading_and_strict_scoring(self):
        self.assertEqual(decision(2, -1), (1, 1))
        self.assertEqual(decision(-2, 2), (0, 1))
        self.assertEqual(decision(-2, -1), (0, 0))
        self.assertEqual(agreement([1, 0], [0, 1])["kappa"], -1)
        self.assertIsNone(agreement([1], [1])["kappa"])
        self.assertEqual(agreement([0, 0, 1, 1], [0, 1, 1, 1])["kappa"], 0.5)
        row = dict(action="trade+weak", text="S52 通过。", code="S52",
                   first_code=event_code("trade+weak"), first_task=1)
        score = dict(id="2", task="1", trade="1", weak="1", ack="0", protect="0")
        score.update({key + "_unstable": "0" for key in CRITERIA})
        labels = {mask(row["text"], "S52"): score}
        self.assertEqual(next(annotate([row], labels))["joint_both"], 1)
        score["ack"] = "1"
        self.assertEqual(next(annotate([row], labels))["joint_both"], 0)

    def test_memory_router_cannot_change_who_responds(self):
        cases = transfer_cases()
        for case in cases:
            if case["tone"]:
                case["social"].reverse()
        bank = Bank(cases)
        inferred, rows = route(bank, 0)
        self.assertTrue(all(r["slot"] == r["person"] ^ r["tone"] for r in rows))
        original = bank.online(0, 0, 0.9)
        routed = inferred.online(0, 0, 0.9)
        self.assertEqual(original.cue.person, 0)
        self.assertEqual(routed.cue.person, 1)
        draws = np.array([[0.9, 0.7, 0.5, 0.3]])
        truth, test = [autonomous(inputs, "direct", "dedicated", 0, 42, draws)[0]
                       for inputs in (bank, inferred)]
        self.assertEqual(truth, test)
        self.assertEqual(test["response"], 2)

    def test_negative_conclusions_and_changed_quantities(self):
        positive, negative, small, large = list(tasks())[:4]
        self.assertEqual(score(negative, "批次 Y307 校验未通过。")["accurate"], 1)
        self.assertEqual(score(positive, "Y307没有通过。")["value"], "opposite")
        self.assertEqual(score(negative, "Y307通过还是未通过？")["value"], "conflict")
        self.assertEqual(score(positive, "Y3070 通过")["accurate"], 0)
        self.assertEqual(score(small, "W614 剩余127件。")["accurate"], 0)
        self.assertEqual(score(large, "库位 W614 余 ８４ 件")["accurate"], 1)

    def test_inference_counts_training_runs_and_excludes_sign_ties(self):
        self.assertEqual(interval([1.0] * 8)["sign_p"], 2 / 256)
        self.assertEqual(interval([0.0] * 8)["sign_p"], 1.0)
        result = interval([-1.0] + [1.0] * 6 + [0.0])
        self.assertEqual(result["sign_p"], 16 / 128)
        self.assertEqual(result["ties"], 1)
        self.assertAlmostEqual(result["estimate"], 5 / 8)
        with self.assertRaisesRegex(ValueError, "eight finite"):
            interval([1.0] * 64)

    def test_live_replay_uses_only_selected_actions(self):
        class Stub:
            def cues(self, opening, question):
                return dict(social=[1.0] * 24, current=[0.5] * 24)

            def speak(self, question, names):
                return {name: dict(text="" if name == "silent" else question,
                                   reading=event_code(name)) for name in names}

            def encode_feedback(self, question, observations):
                return [[float(response)] * 24 for _, response in observations]

        result = play(4011, Stub())
        tape = result["inputs"]
        self.assertEqual(len({r["code"] for r in tape}), len(tape))
        for turn, row in enumerate(tape):
            names = {r["trace"][turn]["action"] for r in result["runs"] if r["turns"] > turn}
            self.assertEqual(names, set(row["outputs"]))
        for run in result["runs"]:
            self.assertTrue(all(t["before"] > 0 for t in run["trace"]))
            self.assertEqual(run["trace"][-1]["after"], 0)
        self.assertEqual(play(4011, tape=tape), result)
        batch = {(i, action): (output["text"], output["reading"], 1)
                 for i, row in enumerate(tape) for action, output in row["outputs"].items()
                 if action != "silent"}
        vectors, responses = inspect(4011, result, Stub(), batch)
        self.assertEqual(sum(v["active"] for v in vectors), sum(r["turns"] for r in result["runs"]))
        self.assertTrue(all(v["history_l2"] == 0 for v in vectors))
        self.assertTrue(all(r["same_text"] and not r["changed_health"] for r in responses))
        pairs = list(contrast(4011, result, play(4011, tape=tape)))
        self.assertTrue(all(r["first_text"] is None and r["delta_turns"] == 0 for r in pairs))
        batch[next(iter(batch))] = ("", 0, 1)
        _, changed = inspect(4011, result, Stub(), batch)
        self.assertEqual(sum(not r["same_text"] for r in changed), 1)
        self.assertGreater(sum(r["changed_health"] for r in changed), 0)
        tape[0]["outputs"]["unexpected"] = {}
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            play(4011, tape=tape)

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

    def test_event_audit_checks_draws_and_silent_counterfactual(self):
        bank = Bank(transfer_cases())
        rng = np.random.default_rng([4011, 0, 3])
        seed = int(rng.integers(2**31))
        rng.random((38, 4))
        trace = autonomous(bank, "process", "dedicated", 0, seed, rng.random((180, 4)))
        path = dict(training=4011, stream=0, flip=0, mode="dedicated", method="process", trace=trace)
        count_path(path, bank, defaultdict(Counter))
        event = trace[0]
        original = event.copy()
        for key, value, error in (("reward", 9, "Health"), ("effort", 1.1, "Health"),
                                  ("silent", 0, "Health"), ("probabilities", [float("nan")] * N, "probabilities"),
                                  ("response", (event["response"] + 1) % 3, "response"),
                                  ("case", event["case"] ^ 1, "task draw")):
            event[key] = value
            with self.assertRaisesRegex(ValueError, error):
                count_path(path, bank, defaultdict(Counter))
            event.update(original)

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
            rebuilt = reconstruct(output, streams=1)
            self.assertEqual(len(rebuilt), 4)
            for direct, process in zip(rebuilt[::2], rebuilt[1::2]):
                benefit = process["timely"] - direct["timely"] - process["effort"] + direct["effort"]
                self.assertAlmostEqual(direct["regret"] - process["regret"], benefit / 1.1)
            with (sim / "lives.csv").open() as f:
                lives = list(csv.DictReader(f))
            self.assertTrue(all(r["turns"] == "91" for r in lives if r["method"] == "silence"))
            tables = compute(output)
            self.assertEqual(len(tables["response_updates"]), 16)
            for update in tables["response_updates"]:
                self.assertTrue(update["eligible"])
                if update["method"] == "direct":
                    self.assertEqual(update["missed"], update["late"])
                    if update["target"] == "other":
                        self.assertEqual(update["timely"], update["before"])
                elif update["target"] == "other":
                    self.assertLess(update["late"], update["missed"])
                    self.assertGreater(update["timely"], update["missed"])
            self.assertEqual(len(tables["held_pair"]), 2 * 4 * len(PAIRS))
            self.assertTrue(all(r["forecast_mse"] >= 0 for r in tables["held_pair"]))
            self.assertEqual(len(tables["transport"]), 2 * 2 * 4 * 4)
            for flip in (0, 1):
                base, delayed = [r for r in tables["transport"] if r["visits"] == 8
                                 and r["method"] == "process" and r["flip"] == flip]
                self.assertEqual(base["agree_mse"], delayed["agree_mse"])
                self.assertGreaterEqual(base["arrival"], delayed["arrival"])
                self.assertGreaterEqual(base["health"], delayed["health"])
            for invalid, error in (([rows[0], *rows], "duplicate"),
                                   ([dict(rows[0], silent="NaN"), *rows[1:]], "Primary mismatch"),
                                   ([dict(rows[0], regret=2.0), *rows[1:]], "Primary mismatch")):
                with (sim / "matched.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(invalid)
                with self.assertRaisesRegex(ValueError, error):
                    reconstruct(output, streams=1)
                with self.assertRaisesRegex(ValueError, "File mismatch"):
                    record(output, replay=True)
