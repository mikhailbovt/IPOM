"""Run the CPU recall control. The predictor receives only the token stream."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from data import stream
from recall import PROFILES, step_through

import ipom

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "mqar.csv"


def prefix_replay(tokens, policy, size):
    """Independent integer implementation. Only completed pairs can be read."""
    output = np.zeros_like(tokens)
    if not size:
        return output
    memory = np.full((len(tokens), size), -1, dtype=np.int32)
    row = np.arange(len(tokens))
    for t in range(2, tokens.shape[1]):
        key = tokens[:, t - 2] % size
        allowed = memory[row, key] < 0 if policy == "first" else np.ones(len(row), dtype=bool)
        memory[row[allowed], key[allowed]] = tokens[allowed, t - 1]
        output[:, t] = memory[row, tokens[:, t] % size].clip(min=0)
    return output


def score(prediction, labels, pairs):
    targets = labels != -100
    if not torch.all(targets.sum(dim=1) == pairs):
        raise ValueError("Unexpected number of targets")
    correct = (prediction == labels)[targets].view(len(labels), pairs)
    return int(correct.sum()), int(correct.all(dim=1).sum())


def run(full):
    torch.set_num_threads(1)
    count = 1000 if full else 16
    print("length  pairs  policy   slots     correct / queries     exact / rows       time")
    for j in range(7):
        pairs = 4 << j
        length = max(64, 4 * pairs)
        seed = 353100113 + 10739 * j
        tokens, labels = stream(count, length, pairs, seed)
        input_sha = sha256(tokens.numpy().tobytes()).hexdigest()
        label_sha = sha256(labels.numpy().tobytes()).hexdigest()
        for policy, slots in PROFILES[j:] + PROFILES[:j]:
            begin = perf_counter()
            guesses, calls = step_through(ipom, tokens, policy, slots)
            elapsed = perf_counter() - begin
            replay = prefix_replay(tokens.numpy(), policy, slots)
            if not np.array_equal(replay, guesses.numpy()):
                raise RuntimeError(f"Prefix replay failed for {pairs}, {policy}, {slots}")
            hits, complete = score(guesses, labels, pairs)
            if (policy, slots) == ("first", 8192) and complete != count:
                raise RuntimeError("Full address space lost an association")
            if policy == "off" and hits:
                raise RuntimeError("Unexpected answer with memory disabled")
            print(
                f"{length:6}  {pairs:5}  {policy:6}  {slots:6}  {hits:10} / {pairs * count:<9}"
                f"  {complete:6} / {count:<4}   {elapsed:7.3f}s",
                flush=True,
            )
            yield dict(
                length=length,
                pairs=pairs,
                seed=seed,
                policy=policy,
                slots=slots,
                hits=hits,
                queries=pairs * count,
                complete=complete,
                rows=count,
                state_bytes=4 * slots + 8 if slots else 0,
                shared_bytes=16384 if slots else 0,
                calls=calls,
                input_sha=input_sha,
                label_sha=label_sha,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("quick", "full"), nargs="?", default="quick")
    parser.add_argument("--csv", type=Path, help="Write counts and input hashes to a new file")
    parser.add_argument(
        "--check", action="store_true", help="Compare all full profiles with the reference"
    )
    args = parser.parse_args()
    if args.check and args.profile != "full":
        parser.error("--check requires full")
    rows = list(run(args.profile == "full"))
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {sum(r['length'] * r['rows'] for r in rows):,} positions by prefix replay.")
    if args.check:
        with REFERENCE.open(encoding="utf8", newline="") as file:
            expected = list(csv.DictReader(file))
        actual = [{k: str(v) for k, v in row.items()} for row in rows]
        if actual != expected:
            raise SystemExit(
                "Counts or input hashes differ from the reference. Inspect --csv output."
            )
        print(f"Matched all {len(rows)} reference rows.")
    for policy, slots in PROFILES:
        totals = Counter()
        for row in rows:
            if row["policy"] == policy and row["slots"] == slots:
                totals.update({k: row[k] for k in ("hits", "queries", "complete", "rows")})
        print(
            f"{policy:6} {slots:4}   {totals['hits']}/{totals['queries']} queries"
            f"   {totals['complete']}/{totals['rows']} sequences"
        )


if __name__ == "__main__":
    main()
