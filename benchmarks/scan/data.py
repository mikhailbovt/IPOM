"""Present only anonymized training pairs, or commands with no answers."""

import re
from hashlib import sha256

import torch

SOURCE = "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f"
FILES = {
    "LICENSE": "5caff9408d400e1d9b271bf48b967154cdf6a37c16c965f91775da3af9291f67",
    "README.md": "a383edc2fcc023202b12cafcf937754a681637afbb4ac930ac577d2fa2036c53",
    "add_prim_split/tasks_test_addprim_jump.txt": "8147ae2651422c701162e174d9d66158daa57858a26b30317ac61797118ac7a5",
    "add_prim_split/tasks_train_addprim_jump.txt": "e3c78485692e028eed4205e1b8b3fd0e785ef2c12d45b5b89204dadf5b239e23",
    "length_split/tasks_test_length.txt": "0760752ed34a75116ae11dcc1ee17526b7500060da1366540730fa24894d7db3",
    "length_split/tasks_train_length.txt": "b034212dc7cf87ce62f3a067dd6ad49c4d5cd18d51d615d13825516bcb1ebbc2",
    "simple_split/tasks_test_simple.txt": "1fe1c8f5a19d0dc40e41bab94278f45f66f3dc415a978bd29855a23440610fc6",
    "simple_split/tasks_train_simple.txt": "941bb8a088c5f53ceff12fde902dc008933cf0c4203cc672c47b5f79d73262dd",
}
STEMS = (("simple_split", "simple"), ("length_split", "length"), ("add_prim_split", "addprim_jump"))
INPUT = [
    "jump",
    "look",
    "run",
    "walk",
    "turn",
    "left",
    "right",
    "around",
    "opposite",
    "twice",
    "thrice",
    "and",
    "after",
]
TARGET = ["I_JUMP", "I_LOOK", "I_RUN", "I_WALK", "I_TURN_LEFT", "I_TURN_RIGHT"]
EOS = 7
LINE = re.compile(r"IN: ([a-z]+(?: [a-z]+)*) OUT: (I_[A-Z_]+(?: I_[A-Z_]+)*)")


def codebook(words, seed):
    order = sorted(words, key=lambda k: sha256(f"{seed}|{k}".encode("ascii")).digest())
    return {t: i + 1 for i, t in enumerate(order)}


def grid(tokens, n):
    if not tokens or len(tokens) > n:
        raise ValueError("row size")
    return tokens + [0] * (n - len(tokens))


def text(root, name):
    raw = (root / name).read_bytes()
    if sha256(raw).hexdigest() != FILES[name]:
        raise ValueError("not the registered corpus")
    return raw.decode("ascii")


def batch(root, index, seed, train):
    folder, kind = STEMS[index]
    mode = "train" if train else "test"
    doc = text(root, f"{folder}/tasks_{mode}_{kind}.txt")
    words = codebook(INPUT, seed)
    answers = codebook(TARGET, seed)
    x, y = [], []
    for line in doc.splitlines():
        m = LINE.fullmatch(line)
        if m is None:
            raise ValueError("input format")
        x.append(grid([words[t] for t in m[1].split()], 9))
        if train:
            y.append(grid([answers[t] for t in m[2].split()] + [EOS], 49))
    result = dict(commands=torch.tensor(x, dtype=torch.long))
    if train:
        result["examples"] = torch.tensor(y, dtype=torch.long)
    return result
