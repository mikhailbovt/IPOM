"""Withdraw one of two observations whose normalized keys overlap."""

from hashlib import sha256

import torch

from ipom import AssociationWindow, delta_update


def main() -> None:
    key = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    other = torch.tensor([[0.6, 0.8]], dtype=torch.float64)
    value = torch.ones(1, 1, dtype=torch.float64)
    memory = AssociationWindow("bench", keys=2, values=1, capacity=4)
    memory.write("early", key, value, at=1, until=12)
    first = memory.matrix(at=1)
    memory.write("late", other, -value, at=2, until=9)
    wrong = memory.matrix(at=3) - first

    payload = memory.to_bytes()
    # In an application the digest comes from the accepted parent state.
    pin = sha256(payload).hexdigest()
    restored = AssociationWindow.restore(payload, owner="bench", expected=pin)
    restored.withdraw("early", at=4)
    direct = delta_update(torch.zeros_like(first), other, -value, alpha=0.0, eta=1.0)
    assert torch.equal(restored.matrix(at=4), direct)
    assert not torch.allclose(direct, wrong)
    print("Stale subtraction", wrong.flatten().tolist())
    print("After withdrawal", direct.flatten().tolist())
    print("First coordinate at tick 8", restored.read(key, at=8).item())
    print("First coordinate at tick 9", restored.read(key, at=9).item())
    assert restored.sources == () and restored.remaining == 2
    assert memory.sources == ("early", "late")

    grouped = AssociationWindow("bench", keys=2, values=1, capacity=4, block=4)
    grouped.write("early", key, value, at=1, until=12)
    grouped.write("late", other, -value, at=2, until=9)
    torch.testing.assert_close(grouped.matrix(at=3), memory.matrix(at=3))
    print("Live products", memory.storage().nodes, "grouped", grouped.storage().nodes)
    grouped.withdraw("early", at=4)
    torch.testing.assert_close(grouped.matrix(at=4), direct)


if __name__ == "__main__":
    main()
