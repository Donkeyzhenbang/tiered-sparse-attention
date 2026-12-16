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
