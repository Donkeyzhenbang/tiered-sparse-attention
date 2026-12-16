"""Matched CUDA Graph A/B for a fixed hot/cold partition. Run from repo root."""

import argparse
import json
import math
import statistics
import subprocess

import torch

from tiered_attn import TieredAttention


def make_ids(b, k, shared, pattern, hot, cold):
    # Hold the number of unique rows fixed. Concentrate extra references
    # on a few rows or spread them evenly. No within-query duplication.
    occurrences = b * k // 2
    unique = occurrences - (b - 1) * shared
    row = torch.randperm(cold)[:unique] + hot
    if pattern == "shared":
        misses = torch.cat(
            [row[:shared].expand(b, -1), row[shared:].view(b, -1)], dim=1
        )
    elif pattern == "even":
        misses = row[torch.arange(occurrences) % unique].view(b, -1)
    else:
        misses = torch.randperm(cold)[:occurrences].view(b, -1) + hot
    assert misses.min() >= hot and misses.max() < hot + cold
    assert misses.unique().numel() == (occurrences if pattern == "unique" else unique)
    return (
        torch.stack(
            [
                torch.cat([m, torch.randperm(hot)[: k // 2]])[torch.randperm(k)]
                for m in misses
            ]
        )
        .int()
        .cuda()
    )


def capture(plan, q, ids):
    for _ in range(4):
        plan(q, ids)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        plan(q, ids)
    return g


def measure(g, count):
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(count):
        g.replay()
    t1.record()
    t1.synchronize()
    return t0.elapsed_time(t1) * 1e3 / count


def run(args):
    b, k, h, d, w = args.batch, args.topk, args.heads, args.dim, args.budget
    torch.manual_seed(args.seed)
    hot = torch.randn(4096, 2, d, dtype=torch.bfloat16, device="cuda")
    cold = torch.randn(131072, 2, d, dtype=torch.bfloat16, pin_memory=True)
    if not args.trace and not (
        k % 2 == 0
        and k <= 2 * len(hot)
        and b * k // 2 <= len(cold)
        and 0 < args.shared_rows < k // 2
    ):
        raise ValueError("invalid synthetic dimensions or --shared-rows")
    if min(args.replays, args.rounds, w) <= 0:
        raise ValueError("replays, rounds and budget must be positive")
    q = torch.randn(b, h, d, device="cuda", dtype=torch.bfloat16)
    ids = torch.empty(b, k, dtype=torch.int32, device="cuda")
    all_kv = torch.cat([hot, cold.cuda()])
    cases = {
        "device": (0, "direct"),
        "direct": (0, "direct"),
        "first": (w, "first"),
        "fanout": (w, "fanout"),
        "full": (min(b * k, len(cold)) if args.trace else b * k // 2, "first"),
    }
    ids.zero_()
    plans = {
        name: TieredAttention(
            all_kv if name == "device" else hot,
            cold[:0] if name == "device" else cold,
            b,
            h,
            k,
            budget,
            policy,
            group_heads=args.group_heads,
        )
        for name, (budget, policy) in cases.items()
    }
    graphs = {name: capture(plan, q, ids) for name, plan in plans.items()}
    rows = []
    if args.trace:
        traces = torch.load(args.trace, map_location="cpu", weights_only=True)
        if (
            not torch.is_tensor(traces)
            or traces.ndim != 3
            or traces.numel() == 0
            or traces.shape[1:] != (b, k)
            or traces.dtype != torch.int32
            or traces.min() < -1
            or traces.max() >= len(all_kv)
        ):
            raise ValueError("expected nonempty int32 [steps,B,K] with valid IDs")
        workloads = ((str(i), step.cuda()) for i, step in enumerate(traces))
    else:
        workloads = (
            (pat, make_ids(b, k, args.shared_rows, pat, len(hot), len(cold)))
            for pat in ["unique", "even", "shared"]
        )
    for pat, step in workloads:
        ids.copy_(step)
        sel = all_kv[ids.long().clamp_min(0)].float()
        logits = q.float() @ sel[:, :, 0].transpose(1, 2) / math.sqrt(d)
        logits.masked_fill_((ids < 0)[:, None], -math.inf)
        ref = logits.softmax(-1).nan_to_num() @ sel[:, :, 1]
        lse = logits.logsumexp(-1)
        cold_ids = ids[ids >= len(hot)]
        unique = cold_ids.unique().numel()
        for name, g in graphs.items():
            for _ in range(6):
                g.replay()
            plan = plans[name]
            torch.testing.assert_close(plan.out, ref, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(plan.lse, lse, atol=2e-5, rtol=2e-5)
            if name == "full":
                assert plan.stats[2].item() == cold_ids.numel()
        times = {name: [] for name in cases}
        for i in range(args.rounds):
            order = list(cases)
            if i % 2:
                order.reverse()
            for name in order:
                times[name].append(measure(graphs[name], args.replays))
        for name, ts in times.items():
            plan = plans[name]
            staged = int((plan.admitted >= 0).sum())
            covered = plan.stats[2].item()
            logical = (
                0
                if name == "device"
                else staged
                + (cold_ids.numel() - covered) * math.ceil(h / plan.group_heads)
            )
            rows.append(
                dict(
                    pattern=pat,
                    policy=name,
                    unique_cold=unique,
                    cold_references=cold_ids.numel(),
                    group_heads=plan.group_heads,
                    budget=plan.budget,
                    staged=staged,
                    covered=covered,
                    estimated_host_rows_last=logical,
                    payload_bytes=plan.stage.nbytes,
                    plan_bytes=plan.workspace_bytes,
                    max_output_error=float((plan.out - ref).abs().max()),
                    median_us=round(statistics.median(ts), 2),
                    round_us=[round(t, 2) for t in ts],
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [
        ("batch", 16),
        ("group-heads", None),
        ("topk", 1024),
        ("heads", 8),
        ("dim", 128),
        ("budget", 128),
        ("shared-rows", 128),
        ("seed", 42),
        ("rounds", 10),
        ("replays", 40),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--trace", help="Local torch.save int32 tensor, see README")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args)
    print(
        json.dumps(
            dict(
                device=torch.cuda.get_device_name(),
                cc=torch.cuda.get_device_capability(),
                torch=torch.__version__,
                nvcc=subprocess.check_output(
                    ["nvcc", "--version"], text=True
                ).splitlines()[-1],
                config={**vars(args), "trace": bool(args.trace)},
                results=data,
            ),
            indent=2,
        )
    )
