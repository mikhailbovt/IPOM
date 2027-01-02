"""Evaluate a finite transducer against an external, pinned SCAN checkout."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import data
import induce
import torch

import ipom

SEEDS = (824167, 824269, 824383)
REFERENCE = Path(__file__).resolve().parents[1] / "results" / "scan.csv"


def held_answers(root, index, seed):
    """Build the answer grid only after all test predictions are available."""
    folder, split = data.STEMS[index]
    text = data.text(root, f"{folder}/tasks_test_{split}.txt")
    codes = data.codebook(data.TARGET, seed)
    rows = []
    for line in text.splitlines():
        _, actions = line.split(" OUT: ")
        values = [codes[word] for word in actions.split()]
        rows.append([*values, data.EOS, *([0] * (48 - len(values)))])
    return torch.tensor(rows, dtype=torch.int8)


def exact(answer, expected):
    if answer.shape != expected.shape or answer.dtype != torch.int8:
        raise ValueError("Incorrect program grid")
    return int((answer == expected).all(dim=1).sum())


def revise(snapshot, address, symbol):
    """Change only the action of this primitive. Other uses of the old action survive."""
    table = ipom.KeyMemory(snapshot["matrix"], snapshot["present"], 1)
    cell = table.read(torch.tensor([address]))[0].clone()
    if cell[0] != induce.HEAD / 16:
        raise ValueError("The target must be a primitive")
    cell[1] = symbol / 16
    updated = table.update(address, cell)
    expected = snapshot["matrix"].clone()
    expected[1, address] = symbol / 16
    if (
        updated.remaining
        or not torch.equal(updated.matrix, expected)
        or not torch.equal(updated.present, snapshot["present"])
    ):
        raise RuntimeError("Unexpected side effect in the rule table")
    return dict(matrix=updated.matrix, present=updated.present)


def compose(snapshot, commands):
    tables = induce.restore(ipom, snapshot)
    x = induce.unpack(commands, 9, 13)
    return induce.pack([induce.decode(tables, "compose", {}, row) for row in x])


def revisions(seed, snapshot, train, test, target):
    jump = data.codebook(data.INPUT, seed)["jump"]
    codes = data.codebook(data.TARGET, seed)
    independent = (train["commands"] != jump).all(dim=1)
    examples = torch.cat((train["commands"], train["examples"]), dim=1)[independent].unique(dim=0)
    previous = examples[:, 9:].to(torch.int8)
    all_inputs = torch.cat((test["commands"], examples[:, :9]))
    for alias, update in (("I_WALK", "I_LOOK"), ("I_RUN", "I_WALK")):
        first = revise(snapshot, jump - 1, codes[alias])
        before = compose(first, all_inputs)
        second = revise(first, jump - 1, codes[update])
        after = compose(second, all_inputs)
        for result, symbol in ((before, alias), (after, update)):
            required = torch.where(target == codes["I_JUMP"], codes[symbol], target)
            if not torch.equal(result, torch.cat((required, previous))):
                raise RuntimeError(f"Failed local revision to {symbol}")
        global_edit = torch.where(before == codes[alias], codes[update], before)
        print(
            f"jump -> {alias} -> {update} | local {len(target)}/{len(target)}"
            f" | preserved {len(previous)}/{len(previous)}"
            f" | global edit {exact(global_edit[: len(target)], required)}/{len(target)}"
            f" | global damage {len(previous) - exact(global_edit[len(target) :], previous)}"
        )


def evaluate(root):
    for name in data.FILES:
        data.text(root, name)
    print(f"SCAN {data.SOURCE} | exact complete programs including stop and padding")
    for i, seed in enumerate(SEEDS):
        split = data.STEMS[i][1]
        training = data.batch(root, i, seed, True)
        test = data.batch(root, i, seed, False)
        fit = induce.fit(ipom, training)
        state = fit["snapshot"]
        inputs = {**test, "snapshot": state}
        panels = induce.predict(ipom, inputs)["panels"]
        panels.extend(induce.predict(ipom, {**inputs, "chunks": fit["chunks"]})["panels"])
        target = held_answers(root, i, seed)
        if len({tuple(t) for t in test["commands"].tolist()}) != len(target):
            raise ValueError("Repeated test command")
        if set(map(tuple, test["commands"].tolist())).intersection(
            map(tuple, training["commands"].tolist())
        ):
            raise ValueError("Train and test commands overlap")
        for panel in panels:
            pred = panel["prediction"]
            score = exact(pred, target)
            print(f"{split:14}  {panel['mode']:8}  {score:5} / {len(target)}")
            yield dict(
                split=split,
                mode=panel["mode"],
                exact=score,
                programs=len(target),
                output_sha=sha256(bytes(pred.reshape(-1).tolist())).hexdigest(),
            )
        if split == "addprim_jump":
            revisions(seed, state, training, test, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root directory of the SCAN dataset")
    parser.add_argument(
        "--check", action="store_true", help="Compare exact scores and output hashes"
    )
    parser.add_argument("--csv", type=Path, help="Save results in a new CSV")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        rows = list(evaluate(args.root))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.check:
        with REFERENCE.open(encoding="utf8", newline="") as file:
            expected = list(csv.DictReader(file))
        if [{k: str(v) for k, v in row.items()} for row in rows] != expected:
            raise SystemExit("SCAN predictions differ from the reference. Inspect --csv output.")
        print(f"Matched all {len(rows)} reference rows.")


if __name__ == "__main__":
    main()
