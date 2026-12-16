import math
import pytest
import torch

from tiered_attn.pages import PageMirror

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
bf = torch.bfloat16


def verify(result, q, table, lengths, kv, scale):
    for b, n in enumerate(lengths.tolist()):
        rows = kv[table[b].long()].reshape(-1, 576)[:n].double()
        logits = q[b].double() @ rows.T * scale
        ref = logits.softmax(-1) @ rows[:, :512]
        torch.testing.assert_close(result[0][b], ref.float(), rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(
            result[1][b], logits.logsumexp(-1).float(), rtol=3e-5, atol=3e-5
        )


@pytest.mark.parametrize("period,budget", [(1, 0), (2, 7), (3, 128)])
def test_paged_graph(period, budget):
    torch.manual_seed(464)
    cache = torch.randn(12, 16, 576, device="cuda", dtype=bf)
    mirror = PageMirror(cache, period=period)
    slots = torch.arange(192, device="cuda", dtype=torch.int64)
    q = torch.randn(3, 16, 576, device="cuda", dtype=bf)
    table = torch.randint(0, 12, (3, 11), device="cuda", dtype=torch.int32)[:, :10]
    lengths = torch.tensor([146, 63, 0], device="cuda", dtype=torch.int32)
    opts = dict(capacity=160, scale=1 / math.sqrt(192), budget=budget)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        mirror.refresh(slots)
        mirror.decode(q, table, lengths, **opts)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        mirror.refresh(slots)
        result = mirror.decode(q, table, lengths, **opts)
    with torch.cuda.stream(s):
        for lens in [[146, 63, 0], [13, 14, 96], [160, 160, 160]]:
            cache.normal_()
            q.normal_()
            table.random_(0, 12)
            table[:, 0] = period - 1
            lengths.copy_(torch.tensor(lens, device="cuda", dtype=torch.int32))
            graph.replay()
            verify(result, q, table, lengths, cache, opts["scale"])
            assert mirror.plan.stats[3].item() == 0
    s.synchronize()


def test_mapped_page_reuse_and_unseen_slots():
    cache = torch.randn(4, 16, 576, device="cuda", dtype=bf)
    q = torch.randn(1, 16, 576, device="cuda", dtype=bf)
    mirror = PageMirror(cache, period=2)
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([18], device="cuda", dtype=torch.int32)

    def decode():
        return mirror.decode(q, table, lengths, capacity=32, scale=0.06, budget=4)

    decode()
    assert mirror.plan.stats[3].item() == 16
    slots = torch.arange(16, 32, dtype=torch.int64, device="cuda")
    mirror.refresh(slots)
    original = cache.clone()
    cache[1].fill_(float("nan"))
    verify(decode(), q, table, lengths, original, 0.06)
    cache[1].normal_()
    mirror.refresh(slots)
    verify(decode(), q, table, lengths, cache, 0.06)
    table[0, 0] = 4
    decode()
    assert mirror.plan.stats[3].item() == 16
    lengths.fill_(33)
    decode()
    assert mirror.plan.stats[3].item() == 32
