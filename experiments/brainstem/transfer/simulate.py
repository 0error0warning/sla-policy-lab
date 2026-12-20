"""Run or exactly replay a single independently trained expression bank."""

import argparse
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from .design import STREAMS
from .trial import Bank, run_stream


TABLES = ("matched", "crossed", "lives")
TRACES = ("paths", "exposures", "snapshots")


def digest(path):
    checksum = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def record(folder, streams=STREAMS, *, replay=False):
    raw = (folder / "bank.json").read_bytes()
    bank_hash = sha256(raw).hexdigest()
    data = json.loads(raw)
    seed = data["metadata"]["seed"]
    bank = Bank(data["cases"])
    output = folder / "simulation"
    manifest = output / "manifest.json"
    if replay:
        saved = json.loads(manifest.read_bytes())
        if saved["bank"] != bank_hash:
            raise ValueError("Bank mismatch")
        streams = saved["streams"]
        for name, checksum in saved["files"].items():
            if digest(output / name) != checksum:
                raise ValueError(f"File mismatch: {name}")
    else:
        output.mkdir(exist_ok=False)

    counts = dict.fromkeys(TABLES + TRACES, 0)
    checksums = {name: sha256() for name in counts}
    with ExitStack() as stack:
        writers = {}
        logs = {}
        if not replay:
            for name in TRACES:
                logs[name] = stack.enter_context(gzip.open(output / f"{name}.jsonl.gz", "wb", compresslevel=2))

        def emit(name, row):
            encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            counts[name] += 1
            checksums[name].update(encoded)
            if replay:
                return
            if name in TRACES:
                logs[name].write(encoded)
            else:
                if name not in writers:
                    f = stack.enter_context((output / f"{name}.csv").open("w", newline="", encoding="utf-8"))
                    writers[name] = csv.DictWriter(f, fieldnames=list(row))
                    writers[name].writeheader()
                writers[name].writerow(row)

        for stream in range(streams):
            run_stream(bank, seed, stream, emit)
            if (stream + 1) % 16 == 0:
                print(f"{seed} {'replay' if replay else 'run'}: {stream+1}/{streams}", flush=True)
    results = dict(bank=bank_hash, streams=streams, counts=counts,
                   records={k: v.hexdigest() for k, v in checksums.items()})
    if replay:
        if any(saved[key] != value for key, value in results.items()):
            raise ValueError("Recomputed trajectories or measurements differ")
        print(f"{seed}: matched histories, crossed probes and {counts['paths']} lives replayed")
    else:
        results["files"] = {p.name: digest(p) for p in sorted(output.iterdir())}
        manifest.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    record(args.folder, replay=args.stage == "replay")
