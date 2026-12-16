import math

import pytest
import torch

from tiered_attn import TieredMLA

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
bf = torch.bfloat16
scale = 1.17 / math.sqrt(192)


def make_cache(rows, packed):
    kv = torch.randn(rows, 576, dtype=bf)
    if not packed:
        return kv, kv.float()
    latent = kv[:, :512].float().reshape(rows, 4, 128)
    # Vary scale across both rows and 128-element groups.
    latent *= 2.0 ** torch.arange(4)[None, :, None]
    scales = torch.exp2(torch.ceil(torch.log2(latent.abs().amax(-1) / 448)))
    raw = (latent / scales[..., None]).to(torch.float8_e4m3fn)
    row = torch.cat(
        [
            raw.view(torch.uint8).flatten(1),
            scales.view(torch.uint8),
            kv[:, 512:].view(torch.uint8),
        ],
        dim=1,
    )
    ref = torch.cat(
        [(raw.float() * scales[..., None]).flatten(1), kv[:, 512:].float()], dim=1
    )
    return row, ref


def check(plan, q, ids, kv, output):
    idx = ids.cpu().long()
    valid = (idx >= 0) & (idx < len(kv))
    rows = kv[idx.clamp(0, len(kv) - 1)].double()
    logits = q.cpu().double() @ rows.transpose(1, 2) * scale
    logits.masked_fill_(~valid[:, None], -math.inf)
    ref = logits.softmax(-1).nan_to_num() @ rows[:, :, :512]
    torch.testing.assert_close(output[0].cpu(), ref.float(), rtol=5e-5, atol=5e-5)
    torch.testing.assert_close(
        output[1].cpu(), logits.logsumexp(-1).float(), rtol=1e-5, atol=1e-5
    )
    assert plan.stats[3].item() == int((~valid & (idx != -1)).sum())


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "heads,k,budget,hot",
    [
        (1, 1, 0, 0),
        (8, 15, 3, 5),
        (16, 129, 15, 20),
        (32, 32, 0, 300),
        (67, 257, 3, 0),
        (128, 2048, 64, 32),
    ],
)
def test_latent(packed, heads, k, budget, hot):
    torch.manual_seed(7)
    cache, ref = make_cache(300, packed)
    q = torch.randn(3, heads, 576, dtype=bf, device="cuda")
    ids = torch.randint(-3, 302, (3, k), dtype=torch.int32, device="cuda")
    ids[0].fill_(-1)
    ids[1, ::3] = 280
    plan = TieredMLA(
        cache[:hot].cuda(), cache[hot:].pin_memory(), 3, heads, k, budget, scale=scale
    )
    check(plan, q, ids, ref, plan(q, ids))


@pytest.mark.parametrize("packed", [False, True])
def test_graph(packed):
    torch.manual_seed(123)
    kv, ref = make_cache(96, packed)
    plan = TieredMLA(kv[:32].cuda(), kv[32:].pin_memory(), 2, 16, 133, 4, scale=scale)
    q = torch.randn(2, 16, 576, dtype=bf, device="cuda")
    ids = torch.zeros(2, 133, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        plan(q, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = plan(q, ids)
    with torch.cuda.stream(stream):
        for low, high in [(32, 96), (0, 32), (-1, 0), (-3, 99), (65, 66)]:
            ids.random_(low, high)
            q.normal_()
            graph.replay()
            check(plan, q, ids, ref, outputs)


def test_absorption_matches_expanded_kv():
    # Exactly representable projections isolate layout and scale from BF16 rounding.
    torch.manual_seed(1234)
    h, k = 16, 133
    x = torch.randn(k, 576, dtype=bf)
    nope = torch.randn(h, 128, dtype=bf)
    rope = torch.randn(h, 64, dtype=bf)
    cols = torch.stack([torch.randperm(512)[:128] for _ in range(h)])
    q = torch.zeros(h, 576, dtype=bf)
    q.scatter_(1, cols, nope)
    q[:, 512:] = rope
    v_proj = torch.randn(h, 512, 128, dtype=torch.double) / math.sqrt(512)
    expanded_keys = x.double()[:, cols].permute(1, 0, 2)
    logits = (expanded_keys * nope.double()[:, None]).sum(
        -1
    ) + rope.double() @ x.double()[:, 512:].T
    expanded_values = x.double()[:, :512] @ v_proj
    ref = torch.bmm((logits * scale).softmax(-1)[:, None], expanded_values)
    plan = TieredMLA(x[:8].cuda(), x[8:].pin_memory(), 1, h, k, 11, scale=scale)
    latent, _ = plan(
        q.cuda()[None], torch.arange(k, device="cuda", dtype=torch.int32)[None]
    )
    got = torch.bmm(latent.cpu().double().transpose(0, 1), v_proj)
    torch.testing.assert_close(got, ref, atol=3e-6, rtol=3e-6)


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_explicit_scale(bad):
    with pytest.raises(ValueError, match="scale"):
        TieredMLA(
            torch.empty(1, 576, dtype=bf, device="cuda"),
            torch.empty(0, 576, dtype=bf),
            1,
            1,
            1,
            0,
            scale=bad,
        )
