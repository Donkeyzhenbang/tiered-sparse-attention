import argparse
import io
import json
import pytest

from benchmarks import serve_probe as probe


def test_stream(monkeypatch):
    def stream(req, timeout):
        assert json.loads(req.data)["return_token_ids"]
        return io.BytesIO(
            b'data: {"choices":[{"prompt_token_ids":[31,10],"token_ids":[11]}]}\n'
            b'data: {"choices":[{"token_ids":[23]}]}\n'
            b"data: [DONE]\n"
        )

    monkeypatch.setattr(probe, "urlopen", stream)
    args = argparse.Namespace(
        model="fixture",
        port=8000,
        repeats=[1],
        requests=2,
        concurrency=[1, 2],
        tokens=2,
    )
    native = probe.run(args)
    trial = probe.run(args)
    assert not probe.compare(native, trial)[0]["divergences"]
    row = trial["scenarios"][0]["requests"][0]
    assert row["ids"] == [11, 23] and row["prompt_tokens"] == 2
    row["ids"][1] = 24
    assert probe.compare(native, trial)[0]["divergences"][0]["first"] == 1
    row["input_id_sha256"] = "different"
    with pytest.raises(ValueError, match="unmatched"):
        probe.compare(native, trial)
