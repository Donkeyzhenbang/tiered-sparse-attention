import math

import pytest
import torch

from tiered_attn import TieredV41

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def rows():
    # Generate the packed bytes independently of the checkpoint benchmark.
    w = torch.randn(11, 512).to(torch.float8_e4m3fn)
    exp = torch.randint(-4, 2, (11, 16))
    window = torch.cat([w.view(torch.uint8), (exp + 127).byte()], -1)
    raw = w.float() * torch.exp2(exp.float()).repeat_interleave(32, 1)
    lut = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6])
    lut = torch.cat([lut, -lut])
    codes = torch.randint(16, (17, 512))
    scales = torch.rand(17, 32).to(torch.float8_e4m3fn)
    packed = (codes[:, ::2] + 16 * codes[:, 1::2]).byte()
    compressed = torch.cat([packed, scales.view(torch.uint8)], -1)
    decoded = lut[codes] * scales.float().repeat_interleave(16, 1)
    return window.cuda(), compressed.pin_memory(), torch.cat([raw, decoded]).cuda()


@pytest.mark.parametrize("budget", [0, 3, 17])
@pytest.mark.parametrize("group", [8, 16, 32])
def test_mixed_graph(budget, group):
    torch.manual_seed(29)
    window, cold, kv = rows()
    b, h, k = 4, 35, 257
    sink = torch.linspace(-14, 14, h, device="cuda")
    plan = TieredV41(window, cold, b, h, k, budget, sink=sink, group_heads=group)
    ids = torch.randint(len(kv), (b, k), device="cuda", dtype=torch.int32)
    q = torch.randn(b, h, 512, device="cuda", dtype=torch.bfloat16)
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        plan(q, ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            plan(q, ids)
        for begin, end in [(0, 28), (0, 11), (11, 28)]:
            ids.random_(begin, end)
            ids[0].fill_(-1)
            ids[1, 0] = len(kv)
            ids[2, 5] = -2
            q.normal_()
            sink.neg_()
            graph.replay()
            valid = (ids >= 0) & (ids < len(kv))
            v = kv[ids.clamp(0, len(kv) - 1).long()]
            score = (q.double() @ v.double().transpose(1, 2)) / math.sqrt(512)
            score.masked_fill_(~valid[:, None], -math.inf)
            score = torch.cat(
                [score, sink.double()[None, :, None].expand(b, -1, -1)], -1
            )
            expected = score.softmax(-1)[..., :-1] @ v.double()
            torch.testing.assert_close(plan.out, expected.float(), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(
                plan.lse, score.logsumexp(-1).float(), rtol=2e-5, atol=2e-5
            )
            assert plan.stats[3].item() == 2
            assert torch.equal(plan.lse[0], sink)


def test_mixed_layout():
    window, cold, _ = rows()
    sink = torch.zeros(8, device="cuda")
    for w, c, s in [
        (window, cold, sink.half()),
        (window, cold[:, :256], sink),
        (window[:, :512], cold, sink),
        (window, cold, sink[:7]),
    ]:
        with pytest.raises(ValueError):
            TieredV41(w, c, 1, 8, 8, 0, sink=s)


@pytest.mark.parametrize(
    "budget,expand", [(0, False), (3, True), (17, True), (17, False)]
)
@pytest.mark.parametrize("split,group", [(16, 8), (32, 16), (64, 32), (128, 16)])
def test_shared_graph(budget, expand, split, group):
    torch.manual_seed(73)
    with torch.cuda.stream(torch.cuda.Stream()):
        window, cold, kv = rows()
        other, other_cold, other_kv = rows()
        b, h, k = 2, 19, 65
        sink = torch.randn(h, device="cuda")
        plan = TieredV41(
            window,
            cold,
            b,
            h,
            k,
            budget,
            sink=sink,
            group_heads=group,
            split_rows=split,
            expand=expand,
        )
        ids = torch.zeros(b, k, device="cuda", dtype=torch.int32)
        queries = torch.randn(2, b, h, 512, device="cuda", dtype=torch.bfloat16)

        def step():
            with plan.share(ids) as apply:
                return [
                    tuple(z.clone() for z in apply(q, w, s))
                    for q, w, s in [
                        (queries[0], window, sink),
                        (queries[1], other, -sink),
                    ]
                ]

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            results = step()
        for j in range(3):
            if j == 2:
                torch.cuda.current_stream().synchronize()
                cold.copy_(other_cold)
                kv[11:] = other_kv[11:]
            if j < 2:
                queries.normal_()
                ids.random_(0 if j == 0 else 11, 28)
                ids[0, :] = -1
                ids[1, :4] = 12
            graph.replay()
            for i, (out, lse) in enumerate(results):
                pool = kv if not i else torch.cat((other_kv[:11], kv[11:]))
                v = pool[ids.clamp_min(0).long()].double()
                logits = queries[i].double() @ v.transpose(1, 2) / math.sqrt(512)
                logits.masked_fill_(ids[:, None] < 0, -torch.inf)
                end = (sink if not i else -sink).double()
                logits = torch.cat((logits, end[None, :, None].expand(b, -1, -1)), -1)
                ref = logits.softmax(-1)[..., :-1] @ v
                torch.testing.assert_close(out, ref.float(), atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(
                    lse, logits.logsumexp(-1).float(), atol=2e-5, rtol=2e-5
                )
            if budget and expand:
                valid = plan.admitted >= 0
                assert torch.equal(
                    plan.stage[valid].float(), kv[11 + plan.admitted[valid].long()]
                )
            assert torch.equal(plan(queries[0], ids)[0], results[0][0])
        torch.cuda.current_stream().synchronize()


def test_route_scope():
    window, cold, _ = rows()
    sink = torch.zeros(8, device="cuda")
    q = torch.zeros(1, 8, 512, device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[11, 11, 12]], device="cuda", dtype=torch.int32)
    for kw in [dict(split_rows=15), dict(expand=1)]:
        with pytest.raises(ValueError):
            TieredV41(window, cold, 1, 8, 3, 2, sink=sink, **kw)
    plan = TieredV41(window, cold, 1, 8, 3, 2, sink=sink, expand=True)
    with plan.share(ids) as apply:
        apply(q, window, sink)
        assert plan.stats.tolist() == [2, 3, 3, 0]
        with pytest.raises(RuntimeError), plan.share(ids):
            pass
        with pytest.raises(RuntimeError):
            plan(q, ids)
        with pytest.raises(ValueError):
            apply(q, window[:-1], sink)
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError):
            apply(q, window, sink)
    with pytest.raises(RuntimeError):
        apply(q, window, sink)
    plan(q, ids)
    assert plan.stats.tolist() == [2, 3, 2, 0]
    direct = TieredV41(window, cold, 1, 8, 3, 0, sink=sink)
    with direct.share(ids) as call, pytest.raises(ValueError):
        ids.resize_(2)
        call(q, window, sink)


def test_candidate_blocks():
    from benchmarks.v41_backbone import candidates

    scores = torch.arange(27, 0, -1, device="cuda").float().expand(3, -1).clone()
    lengths = torch.tensor([27, 16, 0], device="cuda")
    scores.masked_fill_(torch.arange(27, device="cuda") >= lengths[:, None], -torch.inf)
    mask = candidates(scores, lengths, limit=2)
    assert mask.sum(-1).tolist() == [11, 16, 0]
    assert mask[0, :8].all() and mask[0, 24:].all()
