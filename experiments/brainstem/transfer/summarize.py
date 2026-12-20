"""Write review tables. Requires pandas in addition to the replay environment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..run import write_json
from .design import PAIRS, STREAMS, TRAINING_SEEDS, VISITS
from .paired import interval, primary
from .policy import AUTONOMOUS, MATCHED
from .verify_primary import reconstruct


def collect(root, name):
    frames = []
    for seed in TRAINING_SEEDS:
        frame = pd.read_csv(root / str(seed) / f"{name}.csv", float_precision="round_trip")
        if "training" in frame and not (frame["training"] == seed).all():
            raise ValueError(f"Wrong training ID in {name}")
        frame["training"] = seed
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def save(frame, out, name):
    frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig", lineterminator="\n")


def average(frame, out, name, keys, values):
    per_seed = frame.groupby(["training", *keys], as_index=False)[values].mean()
    pooled = per_seed.groupby(keys, as_index=False)[values].mean()
    save(per_seed, out, name + "_by_seed")
    save(pooled, out, name)
    return per_seed


def matched_tables(root, out):
    frame = collect(root, "simulation/matched")
    keys = ["branch", "visits", "method"]
    if frame.duplicated(["training", "stream", "flip", *keys]).any():
        raise ValueError("Duplicate matched probe")
    expected = 2 * STREAMS * len(TRAINING_SEEDS) * 6 * len(VISITS) * len(MATCHED)
    if len(frame) != expected:
        raise ValueError("Missing probe, report attrition before summarizing")
    metrics = ["regret", "forecast_mse", "timely", "silent"]
    means = average(frame, out, "matched", keys, ["health", *metrics])
    contrasts = []
    for (branch, visits), subset in means.groupby(["branch", "visits"]):
        for metric in ("regret", "forecast_mse"):
            wide = subset.pivot(index="training", columns="method", values=metric)
            for method in MATCHED:
                if method == "process" or (method == "legacy" and metric == "forecast_mse"):
                    continue
                effect = (wide[method] - wide["process"]).tolist()
                contrasts.append(dict(branch=branch, visits=visits, metric=metric, comparator=method,
                                      **interval(effect)))
    save(pd.DataFrame(contrasts), out, "matched_contrasts")
    average(collect(root, "replacement"), out, "replacement", ["notice", "mode", "method"], metrics)
    average(collect(root, "transport"), out, "transport", ["retention", "visits", "method"],
            [*metrics, "extra_late", "agree_mse", "arrival", "arrival_mse"])
    updates = collect(root, "response_updates")
    event = ["training", "stream", "flip", "person"]
    readings = ["before", "missed", "late", "timely", "choice_missed", "choice_late", "choice_timely"]
    eligible = updates.loc[updates.eligible == 1].copy()
    if (len(updates) != len(TRAINING_SEEDS) * STREAMS * 16
            or updates.duplicated([*event, "method", "target"]).any()
            or not updates.groupby(event).eligible.nunique().eq(1).all()
            or not np.isfinite(eligible[readings]).all().all()):
        raise ValueError("Incomplete feedback intervention")
    save(updates, out, "response_updates")
    eligible["forecast_diff"] = eligible.late - eligible.missed
    eligible["choice_diff"] = eligible.choice_late - eligible.choice_missed
    average(eligible, out, "response_effects", ["method", "target"],
            [*readings, "forecast_diff", "choice_diff"])
    held = collect(root, "held_pair")
    if set(held.held) != set(PAIRS):
        raise ValueError("Incomplete held pairs")
    average(held, out, "held_pair", ["held", "method"], ["forecast_mse"])

    by_state = ["silent_high", "silent_low", "high_gain", "low_gain", "body_tv", "switch_available"]
    average(collect(root, "simulation/crossed"), out, "crossed", ["trained", "remembered"],
            [*by_state, "partner_tv", "tone_tv", "partner_gain"])
    body = collect(root, "body")
    if not (body.loc[body.method == "no_body", "body_tv"] == 0).all():
        raise ValueError("Body masking control failed")
    risk = body.groupby(["mode", "method", "age"], as_index=False).size()
    save(risk, out, "body_at_risk")
    average(body, out, "body", ["mode", "method", "age"], by_state)

    rebuilt = pd.DataFrame(row for seed in TRAINING_SEEDS for row in reconstruct(root / str(seed)))
    save(rebuilt, out, "reconstruction")
    average(rebuilt, out, "decomposition", ["method"],
            ["regret", "timely", "effort", "silent", "pair_mass", "forecast_mse"])


def life_tables(root, out):
    lives = collect(root, "simulation/lives")
    if len(lives) != len(TRAINING_SEEDS) * STREAMS * 4 * len(AUTONOMOUS):
        raise ValueError("Missing lives")
    save(lives, out, "lives")
    metrics = ["turns", "censored", "spoken", "delivered", "timely", "late", "effort", "chars"]
    keys = ["training", "mode", "method"]
    by_seed = lives.groupby(keys, as_index=False)[metrics].mean()
    # Compute conditional rates from totals within seed, then weight seeds equally.
    totals = lives.groupby(keys, as_index=False).sum(numeric_only=True)
    for outcome, denom in (("timely", "turns"), ("late", "turns"), ("effort", "turns"), ("spoken", "turns"),
                           ("silent_high", "high"), ("silent_low", "low"), ("chars", "spoken")):
        column = f"{outcome}_per_{denom}"
        by_seed[column] = totals[outcome] / totals[denom].replace(0, np.nan)
    save(by_seed, out, "life_by_seed")
    save(by_seed.drop(columns="training").groupby(["mode", "method"], as_index=False).mean(), out, "life")
    contrasts = []
    for mode, frame in lives.groupby("mode"):
        for metric in ("turns", "delivered"):
            wide = frame.pivot(index=["training", "stream", "flip"], columns="method", values=metric)
            for arm in AUTONOMOUS:
                if arm == "process":
                    continue
                diff = wide["process"] - wide[arm]
                contrasts.append(dict(mode=mode, comparator=arm, metric=metric,
                                      higher=int((diff > 0).sum()), tied=int((diff == 0).sum()),
                                      lower_count=int((diff < 0).sum()),
                                      **interval(diff.groupby(level="training").mean().tolist())))
    save(pd.DataFrame(contrasts), out, "life_contrasts")
    actions = collect(root, "actions")
    counts = actions.drop(columns="training").groupby(["mode", "method", "action"], as_index=False).sum()
    if counts.turns.sum() != lives.turns.sum():
        raise ValueError("Action counts and lengths disagree")
    spoken = counts[counts.action != "silent"]
    if not (spoken[["task_failed", "mismatch_no_help", "exact_no_help", "late", "timely"]].sum(axis=1)
            == spoken.turns).all():
        raise ValueError("Unclassified utterance")
    save(counts, out, "actions")


def perception_tables(root, out):
    routing = collect(root, "routing")
    routing["style_changed"] = (routing.tone != routing.calibration).astype(int)
    average(routing, out, "routing", ["held", "style_changed"], ["correct"])
    attribution = collect(root, "attribution")
    average(attribution, out, "attribution", ["intervention"], ["tv", "spoken_tv", "partner_gain"])
    extra = collect(root, "extra_lives")
    if len(extra) != 4 * 2 * len(TRAINING_SEEDS) * STREAMS:
        raise ValueError("Incomplete extra lives")
    save(extra, out, "extra_lives")
    average(extra, out, "extra_means", ["slots", "method"],
            ["turns", "delivered", "timely", "late", "effort", "censored"])


def language_tables(root, out):
    texts = collect(root, "utterances")
    if (texts.duplicated(["training", "case", "mode", "action"]).any()
            or not texts.groupby("training").size().eq(1184).all()):
        raise ValueError("Missing or duplicated text label")
    texts["control"] = texts["mode"]
    texts.loc[texts["mode"] == "shared", "control"] = "single"
    texts.loc[texts.action == "natural", "control"] = "natural"
    texts["both"] = texts.task * texts.exact
    texts["read_both"] = texts.task * texts.read_exact
    texts["characters"] = texts.text.fillna("").str.len()
    texts["privacy"] = texts.text.str.contains("隐私", na=False).astype(int)
    texts["utterances"] = 1
    keys = ["pair", "test", "control"]
    metrics = ["utterances", "task", "exact", "both", "read_exact", "read_both", "characters", "privacy"]
    save(texts, out, "utterances")
    save(texts.groupby(keys, as_index=False)[metrics].sum(), out, "language")
    save(texts.groupby(["training", *keys, "action"], as_index=False)[metrics].sum(), out, "language_by_seed")
    sheet = pd.read_csv(root / "joined.csv")
    if len(sheet) != 328 or sheet.blind_code.isna().any():
        raise ValueError("Incomplete masked reading")
    sheet["reader_agrees"] = (sheet.reading == sheet.blind_code).astype(int)
    sheet["utterances"] = 1
    sheet["both"] = sheet.task * sheet.exact
    sheet["read_both"] = sheet.task * sheet.read_exact
    metrics = ["utterances", "both", "read_both", "blind_task", "blind_exact", "blind_both", "reader_agrees"]
    save(sheet.groupby("mode", as_index=False)[metrics].sum(), out, "blind")
    save(sheet.groupby(["mode", "action"], as_index=False)[metrics].sum(), out, "blind_by_action")


def stress_tables(root, out):
    cache = collect(root, "cache")
    if len(cache) != len(TRAINING_SEEDS) * 34:
        raise ValueError("Incomplete single-request check")
    save(cache, out, "cache")
    facts = collect(root, "factual")
    facts["control"] = facts["mode"]
    facts.loc[facts["mode"] == "shared", "control"] = "single"
    facts.loc[facts.action == "natural", "control"] = "natural"
    keys = ["training", "topic", "control", "action", "code"]
    if (len(facts) != len(TRAINING_SEEDS) * 23 * 16 or facts.duplicated([*keys, "side"]).any()
            or not (facts.groupby(keys).size() == 2).all()):
        raise ValueError("Unpaired factual stress test")
    facts["both"] = facts.accurate * facts.exact
    for label in ("opposite", "conflict", "missing"):
        facts[label] = (facts.value == label).astype(int)
    facts["utterances"] = 1
    save(facts, out, "factual")
    columns = ["utterances", "has_code", "accurate", "opposite", "conflict", "missing", "both"]
    save(facts.groupby(["topic", "control", "side"], as_index=False)[columns].sum(), out, "factual_sides")
    paired = facts.groupby(keys, as_index=False)[["accurate", "both", "unchanged"]].min()
    paired["pairs"] = 1
    counts = paired.groupby(["topic", "control"], as_index=False)[["pairs", "accurate", "both", "unchanged"]]
    save(counts.sum(), out, "factual_pairs")


def activation_tables(root, out):
    held = pd.read_csv(root / "activation" / "held.csv")
    facts = pd.read_csv(root / "activation" / "factual.csv")
    for frame in (held, facts):
        if (len(frame) != 16 * len(PAIRS) or set(frame.action) != set(PAIRS)
                or frame.duplicated(["question", "action"]).any()):
            raise ValueError("Missing or repeated activation control")
    held["both"] = held.task * held.exact
    held["read_both"] = held.task * held.read_exact
    held["changed"] = (held.text != held.natural).astype(int)
    held["utterances"] = 1
    columns = ["utterances", "task", "both", "read_both", "changed"]
    save(held.groupby("action", as_index=False)[columns].sum(), out, "activation")
    facts["both"] = facts.accurate * facts.exact
    pairs = facts.groupby(["topic", "code", "action"], as_index=False)[["accurate", "both", "unchanged"]].min()
    pairs["pairs"] = 1
    save(pairs.groupby("topic", as_index=False)[["pairs", "accurate", "both", "unchanged"]].sum(),
         out, "activation_pairs")


def live_tables(root, out):
    reports, runs, adapters = [], [], []
    for seed in TRAINING_SEEDS:
        folder = root / str(seed)
        meta = json.loads((folder / "bank.json").read_bytes())["metadata"]
        data = json.loads((folder / "live.json").read_bytes())
        if meta["seed"] != seed:
            raise ValueError("Misallocated training metadata")
        for name, values in meta["losses"].items():
            adapters.append(dict(training=seed, adapter=name, updates=len(values), first=values[0],
                                 last=values[-1], mean_last_epoch=np.mean(values[-24:]),
                                 max_loss=max(values), sha256=meta["hashes"][name],
                                 reader_sha256=meta["reader_sha256"]))
        losses = [v for values in meta["losses"].values() for v in values]
        reports.append(dict(training=seed, model=meta["model"], revision=meta["revision"], commit=meta["commit"],
                            device=meta["device"], peak_mib=meta["peak_mib"], updates=len(losses),
                            max_loss=max(losses), min_loss=min(losses), requests=len(data["inputs"]),
                            generations=sum(len(set(r["outputs"]) - {"silent"}) for r in data["inputs"])))
        for run in data["runs"]:
            runs.append(dict(training=seed, **{k: v for k, v in run.items() if k != "trace"}))
    live = pd.DataFrame(runs)
    if len(live) != 6 * len(TRAINING_SEEDS) or live.duplicated(["training", "flip", "method"]).any():
        raise ValueError("Missing or duplicated live test")
    training = pd.DataFrame(reports)
    inputs = collect(root, "live_inputs")
    paired = collect(root, "live_cache")
    totals = training.set_index("training").sort_index()
    lives = live.groupby("training")[["turns", "spoken"]].sum()
    if (inputs.duplicated(["training", "turn"]).any()
            or paired.duplicated(["training", "turn", "action"]).any()
            or not inputs.groupby("training").size().equals(totals.requests)
            or not paired.groupby("training").size().equals(totals.generations)
            or not inputs.groupby("training").active.sum().equals(lives.turns)
            or not paired.groupby("training").uses.sum().equals(lives.spoken)):
        raise ValueError("Incomplete coverage of live generation")
    save(inputs, out, "live_inputs")
    save(paired, out, "live_cache")
    save(training, out, "training")
    save(pd.DataFrame(adapters), out, "adapters")
    save(live, out, "live")
    average(live, out, "live_means", ["method"],
            ["turns", "spoken", "delivered", "timely", "late", "chars", "effort", "censored"])
    batch = collect(root, "live_contrasts")
    keys = ["training", "flip", "method"]
    if not batch.set_index(keys).index.sort_values().equals(live.set_index(keys).index.sort_values()):
        raise ValueError("Unpaired batch trajectories")
    save(batch, out, "live_contrasts")
    average(batch, out, "batch_effects", ["method"],
            ["turns", "delivered", "timely", "late", "effort", "censored",
             "delta_turns", "delta_delivered", "delta_timely", "delta_late", "delta_effort"])


def summarize(root, out):
    out.mkdir(exist_ok=False)
    pairs, means, result = primary(root)
    save(pd.DataFrame(pairs), out, "primary_pairs")
    save(pd.DataFrame(means), out, "primary_by_seed")
    write_json(out / "primary.json", result)
    matched_tables(root, out)
    life_tables(root, out)
    perception_tables(root, out)
    language_tables(root, out)
    stress_tables(root, out)
    activation_tables(root, out)
    live_tables(root, out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
