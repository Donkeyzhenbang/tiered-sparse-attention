import pytest
import torch

from tiered_attn import TieredAttention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
bf = torch.bfloat16


def pool(n, d, host=False):
    return torch.randn(
        n, 2, d, dtype=bf, device="cpu" if host else "cuda", pin_memory=host
    )


def oracle(q, ids, hot, cold):
    # Use separate dense FP64 attention, including duplicate logical occurrences.
    kv = torch.cat((hot.cpu(), cold, torch.zeros(1, 2, q.size(-1), dtype=bf)))
    idx = ids.cpu().long()
    ok = (idx >= 0) & (idx < len(kv) - 1)
    k, v = kv[torch.where(ok, idx, -1)].double().unbind(2)
    x = q.cpu().double() @ k.transpose(1, 2) / q.size(-1) ** 0.5
    x.masked_fill_(~ok[:, None], float("-inf"))
    return ((x.softmax(-1).nan_to_num() @ v).float(), x.logsumexp(-1).float())


def check(plan, q, ids, result):
    for got, want in zip(result, oracle(q, ids, plan.hot, plan.cold)):
        torch.testing.assert_close(got.cpu(), want, atol=2e-5, rtol=2e-5)
    host_ids = ids.cpu().long() - len(plan.hot)
    valid = (host_ids >= 0) & (host_ids < len(plan.cold))
    counts = torch.bincount(host_ids[valid], minlength=len(plan.cold))
    selected = [i for i in plan.admitted.tolist() if i >= 0]
    assert len(set(selected)) == len(selected) <= plan.budget
    bad = int(((ids < -1) | (ids >= len(plan.hot) + len(plan.cold))).sum())
    if plan.budget:
        assert plan.stats.tolist() == [
            int((counts > 0).sum()),
            int(valid.sum()),
            sum(int(counts[i]) for i in selected),
            bad,
        ]
        if plan.policy == "fanout":
            eligible = [
                i
                for i, n in enumerate(counts.tolist())
                if n * ((plan.heads + 7) // 8) > 1
            ]
            expected = sorted(eligible, key=lambda i: (-int(counts[i]), i))[
                : plan.budget
            ]
            assert sorted(selected) == sorted(expected)
        else:
            assert len(selected) == min(plan.budget, int((counts > 0).sum()))
    else:
        assert plan.stats.tolist() == [0, 0, 0, bad]


@pytest.mark.parametrize("policy", ["first", "fanout", "direct"])
@pytest.mark.parametrize(
    "d,h,k,nh,nc",
    [
        (64, 1, 1, 0, 8),
        (64, 7, 31, 4, 0),
        (128, 9, 33, 8, 77),
        (64, 8, 128, 27, 23),
        (128, 16, 129, 0, 100),
        (64, 3, 401, 39, 300),
        (128, 2, 3, 0, 0),
    ],
)
def test_mixed(policy, d, h, k, nh, nc):
    torch.manual_seed(430)
    hot, cold = pool(nh, d), pool(nc, d, True)
    ids = torch.randint(-2, nh + nc + 2, (4, k), device="cuda", dtype=torch.int32)
    ids[0].fill_(-1)
    ids[-1].fill_(nh)
    q = torch.randn(4, h, d, device="cuda", dtype=bf)
    plan = TieredAttention(
        hot, cold, 4, h, k, min(7, nc, 4 * k) if policy != "direct" else 0, policy
    )
    check(plan, q, ids, plan(q, ids))


@pytest.mark.parametrize("policy", ["first", "fanout", "direct"])
def test_replay(policy):
    torch.manual_seed(4)
    hot, cold = pool(32, 128), pool(512, 128, True)
    ids = torch.zeros(4, 145, device="cuda", dtype=torch.int32)
    q = torch.randn(4, 11, 128, dtype=bf, device="cuda")
    plan = TieredAttention(
        hot, cold, 4, 11, 145, 0 if policy == "direct" else 19, policy
    )
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            plan(q, ids)
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        result = plan(q, ids)
    with torch.cuda.stream(s):
        for lo, hi in [(0, 32), (32, 544), (125, 128), (-1, 0), (-4, 560), (32, 544)]:
            ids.random_(lo, hi)
            q.normal_()
            g.replay()
            check(plan, q, ids, result)
    s.synchronize()


def test_collision_and_equal_counts():
    # Six cold IDs with the same low bits in a 32-slot table.
    hot, cold = pool(3, 64), pool(200, 64, True)
    ids = torch.tensor(
        [[3, 35, 67, 99, 131, 163, 163]] * 2, dtype=torch.int32, device="cuda"
    )
    q = torch.randn(2, 8, 64, device="cuda", dtype=bf)
    plan = TieredAttention(hot, cold, 2, 8, 7, 2)
    check(plan, q, ids, plan(q, ids))
    assert sorted(plan.admitted.tolist()) == [0, 160]


def test_input_contract():
    hot, cold = pool(3, 64), pool(200, 64, True)
    with pytest.raises(ValueError, match="pinned"):
        TieredAttention(hot, torch.empty_like(cold, pin_memory=False), 1, 1, 5, 1)
    with pytest.raises(ValueError, match="budget"):
        TieredAttention(hot, cold, 1, 1, 5, 6)
    plan = TieredAttention(hot, cold, 1, 1, 5, 1)
    ids = torch.zeros(1, 5, dtype=torch.int32, device="cuda")
    q = torch.randn(1, 1, 64, device="cuda", dtype=bf)
    for a, b in [(q.float(), ids), (q, ids.long()), (q, ids.cpu()), (q, ids[:, :4])]:
        with pytest.raises(ValueError):
            plan(a, b)
    hot.resize_(1, 2, 64)
    with pytest.raises(ValueError, match="storage"):
        plan(q, ids)
