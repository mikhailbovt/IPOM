"""Change the evidence for one directory entry in a series of short processes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import register
import torch
import training

import ipom

PHASES = ("start", "move", "withdraw", "clear")
QUESTIONS = {0: "Orchid city", 1: "district Orchid", 2: "Pine zone"}


def answers(draft):
    """Read the neighboring record first so the final release describes Orchid."""
    return {
        name: int(register.lookup(draft, f"query{i}").argmax(1).item())
        for i, name in ((2, "neighbor"), (0, "town"), (1, "district"))
    }


def new_directory(book, model):
    digest, head = register.install(book, model, 1)
    d = book.edit(head, image=digest, drivers=register.drivers())
    codes = [1, 1, 3, 0, 0, 0]
    keys = [key for pair in register.PAIRS for key in pair]
    reports = {k: torch.tensor([n]) for k, n in zip(keys, codes, strict=True)}
    register.initialize(d, reports, torch.tensor([[4, 3, 2, 1]]), QUESTIONS)
    return digest, d


def restore(home, book, action):
    pin = json.loads(max(home.glob("*.json")).read_text(encoding="utf-8"))
    stamp = ipom.Stamp(**pin["stamp"])
    if book.verify() != stamp:
        raise ipom.Conflict("the receipt does not match this journal")
    if action != "show" and PHASES.index(action) != PHASES.index(pin["action"]) + 1:
        raise ipom.Conflict("unexpected command for this directory")
    digest = pin["image"]
    return digest, book.edit(stamp, image=digest, drivers=register.drivers())


def apply(draft, action):
    if action == "start":
        moved = training.report(torch.tensor([2]))
        branch = draft.imagine("relocation", first=moved, second=moved)
        try:
            return {"imagined": answers(branch)}
        finally:
            branch.cancel()
    if action == "move":
        register.correct(draft, "first", torch.tensor([2]), source="new-address")
    if action == "withdraw":
        register.withdraw(draft, "second", source="original-second", absence="outdated", batch=1)
    if action == "clear":
        register.withdraw(draft, "first", source="new-address", absence="unknown", batch=1)
    return {}


def run(home, action):
    fresh = action == "start"
    if fresh:
        home.mkdir()
        model = training.train(training.Principles(1423501))
    with (
        torch.no_grad(),
        ipom.Life(
            home / "directory.db",
            owner="team",
            application="directory",
            storage=ipom.RowDeltaJournal,
            create=fresh,
            prepared=True,
        ) as book,
    ):
        image, draft = new_directory(book, model) if fresh else restore(home, book, action)
        report = apply(draft, action)
        report.update(answers(draft))
        report["sources"] = sorted(draft.explain("result").sources)
        if action == "show":
            draft.cancel()
            return dict(report, generation=book.verify().generation)
        ack = draft.commit(action, release="result")
        if ack.stamp != book.verify() or ack.response is None:
            raise ipom.Conflict("could not verify the answer")
        released = int(ipom.decode(ack.response)["value"].argmax(1).item())
        if released != report["district"]:
            raise ipom.Conflict("the committed reply differs from the local answer")
        pin = dict(stamp=asdict(ack.stamp), image=image, action=action)
        with (home / f"{ack.stamp.generation:08d}.json").open("x", encoding="utf-8") as file:
            json.dump(pin, file, indent=2)
        return dict(report, generation=ack.stamp.generation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*PHASES, "show"))
    parser.add_argument("home", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(run(args.home, args.action), indent=2))
