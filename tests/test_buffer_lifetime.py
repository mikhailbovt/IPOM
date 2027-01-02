"""Exercise ownership even when the cyclic collector does no work."""

import gc
from io import BytesIO

import pytest
import torch

import ipom.codec as codec


@pytest.fixture
def collection_paused():
    active = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if active:
            gc.enable()


@pytest.mark.parametrize("bad", [False, True])
def test_encoder_closes_each_buffer(collection_paused, monkeypatch, bad):
    sinks = []

    def capture():
        sink = BytesIO()
        sinks.append(sink)
        return sink

    monkeypatch.setattr(codec, "BytesIO", capture)
    for step in range(6):
        row = {"sample": torch.full((2048,), step), "z": [step, object() if bad else None]}
        if bad:
            with pytest.raises(TypeError):
                codec.encode(row)
        else:
            raw = codec.encode(row)
            assert torch.equal(codec.decode(raw)["sample"], row["sample"])
        assert sinks[-1].closed


@pytest.mark.parametrize("mode", ["valid", "truncated", "trailing", "unknown", "nan"])
def test_input_view_is_released(collection_paused, monkeypatch, mode):
    views = []

    def capture(data):
        view = memoryview(data)
        views.append(view)
        return view

    monkeypatch.setattr(codec, "memoryview", capture, raising=False)
    sample = torch.arange(2048, dtype=torch.float32)
    raw = codec.encode({"values": sample})
    if mode == "valid":
        result = codec.decode(raw)
        result["values"].add_(1)
        assert torch.equal(result["values"], sample + 1)
    else:
        invalid = {
            "truncated": raw[:-1],
            "trailing": raw + b"0",
            "unknown": raw[:5] + b"X",
            "nan": raw[:-4] + b"\x00\x00\xc0\x7f",
        }
        with pytest.raises(ValueError):
            codec.decode(invalid[mode])
    assert len(views) == 1
    with pytest.raises(ValueError):
        views[0].tobytes()


def test_distinct_storage_across_decodes(collection_paused):
    raw = codec.encode([torch.ones(80), {"next": torch.arange(12)}])
    x = codec.decode(raw)
    y = codec.decode(raw)
    x[0].zero_()
    x[1]["next"].fill_(1)
    assert torch.equal(y[0], torch.ones(80))
    assert torch.equal(y[1]["next"], torch.arange(12))
