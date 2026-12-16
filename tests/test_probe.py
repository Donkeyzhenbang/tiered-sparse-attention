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


def test_shared_prefix():
    a, b = (probe.prompt(i, 64, True) for i in (5, 6))
    assert a != b and a[:2000] == b[:2000]


def test_worker_evidence():
    from benchmarks.check_service import active, audit

    def event(i, step=1, staged=4):
        return "worker TSA_AUDIT " + json.dumps(
            dict(
                layer=f"model.layers.{i}.self_attn.attn",
                step=step,
                batch=4,
                capacity=128,
                stats=[16, 27, staged, 0],
                max_abs=0.001,
                mean_abs=0.0001,
            )
        )

    records = [event(i, s) for s in [1, 2] for i in [0, 1]]
    result = audit(records, 2, True)
    assert result["cold_occurrences"] == 108
    assert result["staged_occurrences"] == 16
    assert result["direct_occurrences"] == 92
    for bad in [
        records[:-1],
        records[1:],
        records + records,
        [],
        [event(0), event(1, staged=0)],
    ]:
        with pytest.raises(ValueError):
            audit(bad, 2, True)
    assert audit([event(0, staged=0)], 1)["staged_occurrences"] == 0
    marker = "TSA_ACTIVE model.layers.0.self_attn.attn"
    assert active([marker], 1)["active_layers"] == 1
    with pytest.raises(ValueError):
        active([marker, marker], 2)


def test_quality_reports_first_difference(monkeypatch):
    from benchmarks import quality_probe as qa

    def complete(req, timeout):
        body = json.loads(req.data)
        assert body["logprobs"] == 5 and body["temperature"] == 0
        choice = dict(
            text=" 21",
            prompt_token_ids=[42],
            token_ids=[3, 4],
            logprobs=dict(
                top_logprobs=[{"a": -0.2, "b": -0.6}, {"a": -1.0, "b": -1.125}]
            ),
        )
        return io.BytesIO(json.dumps(dict(choices=[choice])).encode())

    monkeypatch.setattr(qa, "urlopen", complete)
    monkeypatch.setattr(qa, "examples", lambda: [("test", "example", "21")])
    rows = qa.collect(8000, "fixture")
    assert rows[0]["correct"]
    diff = qa.compare(rows, [dict(rows[0], ids=[3, 8])])["test"]["differences"]
    assert diff[0]["step"] == 1 and diff[0]["native_gap"] == 0.125
    with pytest.raises(ValueError):
        qa.compare(rows, [dict(rows[0], prompt_hash="wrong")])


def test_numeric_diagnostic():
    from benchmarks.quality_probe import numeric_match

    row = dict(task="retrieval", answer="The access code is 3000.", target="3000")
    assert numeric_match(row)
    for bad in ["30000", "3000.5", "3001 or 3000", "-3000", "3000 is incorrect"]:
        assert not numeric_match(dict(row, answer=bad))
    assert numeric_match(dict(task="addition", answer="78 + 29 = 107", target="107"))


def test_forced_tail():
    from benchmarks.service_report import answer

    assert answer([2, 3, 9, 11, 9], 9) == [2, 3]
    assert answer([2, 3, 11], 9) == [2, 3, 11]
    assert answer([9, 11], 9) == []
