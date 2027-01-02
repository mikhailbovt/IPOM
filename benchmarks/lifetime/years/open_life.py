# Isolated workers set the import path before loading dependencies.
# ruff: noqa: E402
"""One life per seed. Do not send future observations to the active holder."""

import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import numpy as np
from coupling import lessons
from ledger import questions, stream

for item in json.loads(Path("spec.json").read_bytes()):
    path = Path(item["name"])
    path.mkdir()
    freq = item["rate"]
    days = item["days"]
    events = stream(item["seed"], item["domain"], item["pair"], item["twin"], max(days), freq)
    offset = 0
    for day in days:
        end = 32 + day * freq
        np.save(path / f"events{day}.npy", events[offset:end], allow_pickle=False)
        np.save(path / f"questions{day}.npy", questions(day, item["pair"]), allow_pickle=False)
        lessons(path, item, day)
        offset = end
    assert offset == len(events)
