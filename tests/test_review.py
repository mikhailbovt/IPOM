from dataclasses import replace

import pytest

from ipom import Conflict, Corrupt, Inspection, Journal, Record, Stamp


def create(tmp_path):
    return Journal(tmp_path / "review.db", owner="owner", contract="v1", create=True)


def history(j):
    genesis = j.snapshot().stamp
    initial = j.publish(
        genesis,
        "first",
        {
            "a": Record("observation", "sample", 7, source="source-a"),
            "b": Record("inferred", "double", 14, ("a",)),
            "c": Record("imagined", "double", 16, ("a",), branch="fork"),
        },
        release="b",
    )
    current = j.publish(
        initial.stamp,
        "second",
        {"later": Record("observation", "sample", 9, source="source-later")},
        drop=("a",),
    )
    return genesis, initial.stamp, current.stamp


def test_recorded_cut_is_never_live_payload(tmp_path):
    with create(tmp_path) as j:
        start, initial, now = history(j)
        assert j.review(start) == Inspection(start, "", None, {})
        proof = j.review(initial)
        assert proof.request == "first" and proof.issued == "b"
        assert set(proof.addresses) == {"a", "b", "c"}
        a, b, c = (proof.addresses[name] for name in "abc")
        assert a.source == "source-a" and a.generation == 1
        assert b.parents == c.parents == {"a": a.version}
        assert c.branch == "fork" and b.branch is None
        assert not hasattr(proof, "read") and not hasattr(a, "value")
        with pytest.raises(TypeError):
            b.parents["future"] = "x"
        with pytest.raises(TypeError):
            proof.addresses["d"] = a
        assert set(j.review(now).addresses) == {"later"}
        with pytest.raises(Conflict):
            j.snapshot(expected=initial)
        assert j.lookup("first").response is None and j.verify() == now


@pytest.mark.parametrize("bad", [None, 0, "first", {"generation": 1}, Stamp(2**63, "0" * 64)])
def test_require_concrete_stamps(tmp_path, bad):
    with create(tmp_path) as j, pytest.raises(ValueError):
        j.review(bad)


@pytest.mark.parametrize("generation", [0, 1, 2, 3, 4])
def test_no_implicit_selection(tmp_path, generation):
    with create(tmp_path) as j, pytest.raises(Conflict):
        history(j)
        j.review(Stamp(generation, "0" * 64))


@pytest.mark.parametrize("generation", [0, 1, 2])
def test_other_life_same_owner(tmp_path, generation):
    with create(tmp_path) as j:
        stamps = history(j)
    with Journal(tmp_path / "other", owner="owner", contract="v1", create=True) as other:
        history(other)
        with pytest.raises(Conflict):
            other.review(stamps[generation])


@pytest.mark.parametrize("failure", ["predecessor", "payload", "description", "source"])
def test_deliberate_archive_damage(tmp_path, failure):
    with create(tmp_path) as j:
        _start, initial, _now = history(j)
        old = j.review(initial).addresses["a"]
        if failure == "predecessor":
            j._db.execute("UPDATE history SET data=x'00' WHERE generation=0")
        elif failure == "payload":
            from ipom import decode

            key = decode(j._block(old.version))["body"]
            j._db.execute("DELETE FROM blocks WHERE digest=?", (key,))
        elif failure == "description":
            j._db.execute("DELETE FROM blocks WHERE digest=?", (old.version,))
        else:
            j._db.execute("UPDATE sources SET generation=2 WHERE id='source-a'")
        with pytest.raises(Corrupt):
            j.review(initial)


def test_inspection_survives_further_writes(tmp_path):
    with create(tmp_path) as j:
        stamps = history(j)
        before = j.review(stamps[-1])
        j.publish(stamps[-1], "third", {"later": Record("observation", "sample", 1, source="last")})
        assert j.review(stamps[-1]) == before
        assert before.addresses["later"].source == "source-later"
        with pytest.raises(Conflict):
            j.review(replace(stamps[-1], generation=1))
