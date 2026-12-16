"""Replay the 40 V4.1-Flash backbone attention calls with synthetic layer inputs."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from benchmarks.replay import measure
from benchmarks.v41_fetch import DEFAULT, MANIFEST, REV, digest, layer_path
from benchmarks.v41_layer import BF, E4, dequantize, fp4, fp8, rope
from tiered_attn import TieredV41

KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (*KV_SOURCES, 24, 28, 32, 36)


def layer_weights(path, expected):
    if digest(path) != expected:
        raise ValueError(f"wrong checkpoint data: {path}")
    buf = bytearray(path.read_bytes())
    base = int.from_bytes(buf[:8], "little") + 8
    types = {"BF16": BF, "F32": torch.float32, "F8_E4M3": E4, "F8_E8M0": torch.uint8}
    tensors = {}
    for key, d in json.loads(buf[8:base]).items():
        tensors[key] = (
            torch.frombuffer(
                buf,
                dtype=types[d["dtype"]],
                count=math.prod(d["shape"]),
                offset=base + d["data_offsets"][0],
            )
            .view(d["shape"])
            .cuda()
        )
    return dequantize(tensors)


def candidates(scores, lengths, limit=2048):
    """Keep the newest visible block and rank the rest by their maximum."""
    width = scores.size(-1)
    blocks = (
        F.pad(scores, (0, -width % 8), value=-torch.inf).unflatten(-1, (-1, 8)).amax(-1)
    )
    newest = (lengths - 1) // 8
    blocks.scatter_(1, newest.clamp_min(0)[:, None], torch.inf)
    val, idx = blocks.topk(min(limit, blocks.size(-1)))
    keep = torch.zeros_like(blocks, dtype=torch.bool)
    keep.scatter_(1, idx, (val > -torch.inf) & (lengths[:, None] > 0))
    return keep.repeat_interleave(8, dim=-1)[:, :width]


def linear(w, x, key):
    # Simulate the per-32 activation scale on FP8 linear layers.
    if key + ".scale" in w:
        _, x = fp8(x)
    return F.linear(x.float(), w[key + ".weight"].float()).to(BF)


def norm(w, x, key):
    return F.rms_norm(x.float(), (x.shape[-1],), w[key + ".weight"].float(), 1e-20).to(
        BF
    )


def compress(w, x, pos, ratio):
    if ratio == 2:
        logits = F.linear(x.float(), w["compressor.wgate.weight"].float()).view(
            -1, 2, 512
        )
        pair = F.linear(x.float(), w["compressor.wkv.weight"].float()).view(-1, 2, 512)
        latent = (pair * logits.softmax(1)).sum(1).to(BF)
    else:
        latent = linear(w, x, "compressor.wkv")
    latent = norm(w, latent, "compressor.norm")
    key = norm(w, linear(w, latent, "indexer.wk"), "indexer.k_norm")
    _, ik = fp4(rope(key, pos[::ratio]), 32)
    raw, decoded = fp4(rope(latent, pos[::ratio]), 16)
    return raw, decoded, ik


def select(w, x, qr, ends, ik, ratio, mask):
    t = len(ends)
    _, iq = fp4(rope(linear(w, qr, "indexer.wq_b").view(t, 32, 128), ends), 32)
    head = linear(w, x, "indexer.weights_proj").float() / math.sqrt(128 * 32)
    scores = ((iq @ ik.T).relu() * head.unsqueeze(-1)).sum(1)
    lengths = (ends + 1) // ratio
    scores.masked_fill_(
        torch.arange(len(ik), device=ends.device) >= lengths[:, None], -math.inf
    )
    if mask is not None:
        scores.masked_fill_(~mask, -math.inf)
    best, selected = scores.topk(512, sorted=False)
    assert best.isfinite().all() and (selected < lengths[:, None]).all()
    return selected.sort(-1).values, scores


def reference(q, values, sink):
    logits = (q.float() @ values.transpose(1, 2)) / math.sqrt(512)
    logits = torch.cat([logits, sink[None, :, None].expand(len(q), -1, -1)], -1)
    return logits.softmax(-1)[..., :-1] @ values, logits.logsumexp(-1)


def project(w, y, ends, window_only):
    x = rope(y.to(BF), ends, inverse=True, window_only=window_only).reshape(
        len(y), 8, -1
    )
    _, a = fp8(x)
    o = torch.einsum("bgd,grd->bgr", a, w["wo_a.weight"].float().view(8, 1024, -1))
    return linear(w, o.flatten(1).to(BF), "wo_b").float()


@dataclass
class Group:
    source: int
    host: torch.Tensor
    ids: torch.Tensor
    layers: list
    checked: list


def prepare(cache, n, t):
    manifest = json.loads(MANIFEST.read_text())
    pos = torch.arange(n, device="cuda")
    ends = pos[-t:]
    local = pos[:t, None] + pos[None, :128]
    groups, records = [], []
    host = torch.empty(0, 288, dtype=torch.uint8)
    source = -1
    mask = None
    for i in range(40):
        w = layer_weights(layer_path(cache, i), manifest[str(i)])
        assert ("compressor.wkv.weight" in w) == (i in KV_SOURCES)
        assert ("indexer.wq_b.weight" in w) == (i in INDEX_SOURCES)
        window_only = i < 2
        ratio = 2 if i < 20 else 1
        # A new synthetic activation stream for each layer. Only the source
        # needs history beyond the union of the final t sliding windows.
        torch.manual_seed(17 + i)
        size = 127 + t
        if i in KV_SOURCES:
            source = i
            chunks = []
            for p in pos.split(4096):
                x = torch.randn(len(p), 5120, device="cuda", dtype=BF)
                chunks.append(compress(w, x, p, ratio))
            raw, cold, ik = (torch.cat(v) for v in zip(*chunks))
            host = raw.cpu().pin_memory()
            del raw, chunks
            x = x[-size:]
        else:
            x = torch.randn(size, 5120, device="cuda", dtype=BF)
        qr = norm(w, linear(w, x[-t:], "wq_a"), "q_norm")
        q = rope(linear(w, qr, "wq_b").view(t, 64, 512), ends, window_only=window_only)
        window, win = fp8(
            rope(
                norm(w, linear(w, x, "wkv"), "kv_norm"),
                pos[-size:],
                window_only=window_only,
            )
        )
        sink = w["attn_sink"]
        if i in INDEX_SOURCES:
            index_source = i
            sel, scores = select(w, x[-t:], qr, ends, ik, ratio, mask)
            if i == 20:
                mask = candidates(scores, ends + 1)
            elif i > 20:
                assert mask.gather(1, sel).all()
            distinct = sel.unique().numel()
            ids = torch.cat([local, sel + size], 1).int()
        if window_only or i in INDEX_SOURCES:
            groups.append(
                Group(source, host, local.int() if window_only else ids, [], [])
            )
        group = groups[-1]
        values = win[local] if window_only else torch.cat([win[local], cold[sel]], 1)
        ref, lse = reference(q, values, sink)
        group.layers.append((q, window, sink, ref, lse))
        # Check the output projection before releasing this layer's weights.
        check = build_plan(group, 16, 16 if t == 1 else 32, True, False)
        with check.share(group.ids) as apply:
            out, _ = apply(q, window, sink)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        group.checked.append(out.clone())
        expected = project(w, ref, ends, window_only)
        actual = project(w, out, ends, window_only)
        cosine = F.cosine_similarity(expected, actual).min().item()
        assert cosine > 0.999
        if not window_only:
            assert check.stats.tolist() == [distinct, 512 * t, 512 * t, 0]
        records.append(
            dict(
                layer=i,
                kv_source=source,
                index_source=index_source if not window_only else -1,
                distinct=0 if window_only else distinct,
                index_sha256=hashlib.sha256(
                    group.ids.cpu().numpy().tobytes()
                ).hexdigest(),
                projected_cosine_min=cosine,
                projected_relative_l2=(
                    (actual - expected).norm() / expected.norm()
                ).item(),
            )
        )
        del w, check
    return groups, records


def build_plan(group, heads, split, expand, direct, fixed_bytes=False):
    _, window, sink, _, _ = group.layers[0]
    t, k = group.ids.shape
    budget = 0 if direct or not len(group.host) else t * 512
    if fixed_bytes:
        budget = budget * 288 // 1024
    return TieredV41(
        window,
        group.host,
        t,
        64,
        k,
        budget,
        sink=sink,
        policy="first",
        group_heads=heads,
        split_rows=split,
        expand=expand,
    )


def execute(groups, plans, share, save=False):
    snapshots = []
    for g in groups:
        plan = plans[g.source]
        chunks = [g.layers] if share else ([layer] for layer in g.layers)
        for chunk in chunks:
            with plan.share(g.ids) as apply:
                for q, window, sink, _, _ in chunk:
                    out, lse = apply(q, window, sink)
                    if save:
                        snapshots.append((out.clone(), lse.clone(), plan.stats.clone()))
    return snapshots


def capture(groups, plans, share, direct):
    execute(groups, plans, share)
    verify = torch.cuda.CUDAGraph()
    with torch.cuda.graph(verify, stream=torch.cuda.current_stream()):
        snapshots = execute(groups, plans, share, True)
    verify.replay()
    max_abs = max_lse = 0
    assert len(snapshots) == 40
    for (_, _, _, ref, lref), (out, lse, stats) in zip(
        (layer for g in groups for layer in g.layers), snapshots, strict=True
    ):
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(lse, lref, rtol=3e-5, atol=3e-5)
        assert stats[3].item() == 0
        max_abs = max(max_abs, (out - ref).abs().max().item())
        max_lse = max(max_lse, (lse - lref).abs().max().item())
    if share and plans[2].expand:
        # These are the exact outputs that were taken through wo_a and wo_b.
        for (out, _, _), checked in zip(
            snapshots, (x for g in groups for x in g.checked), strict=True
        ):
            assert torch.equal(out, checked)
    payload = sum(
        min(stats[0].item(), plans[2].budget) * 288
        for i, (_, _, stats) in enumerate(snapshots)
        if not share or i in INDEX_SOURCES
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        execute(groups, plans, share)
    return graph, dict(
        max_abs_latent=max_abs,
        max_abs_lse=max_lse,
        staged_bytes=None if direct else payload,
        unstaged_references=sum(
            (512 * plans[2].batch - stats[2].item()) for _, _, stats in snapshots[2:]
        ),
        slots_per_source=plans[2].budget,
        stage_bytes_per_source=plans[2].stage.nbytes,
        workspace_bytes=sum(p.workspace_bytes for p in plans.values()),
        round_us=[],
    )


@torch.inference_mode()
def run(cache, n, t):
    torch.backends.cuda.matmul.allow_tf32 = False
    groups, layers = prepare(cache, n, t)
    tile = 16 if t == 1 else 32
    arms = [
        ("direct", 16, tile, False, False),
        ("original", 32, 128, False, False),
        ("packed", 16, tile, False, False),
        ("packed_shared", 16, tile, False, True),
        ("expanded", 16, tile, True, False),
        ("expanded_shared", 16, tile, True, True),
        ("expanded_capped", 16, tile, True, True),
    ]
    graphs, records, owners = [], {}, []
    for name, heads, split, expand, share in arms:
        plans = {}
        for g in groups:
            if g.source not in plans:
                plans[g.source] = build_plan(
                    g,
                    heads,
                    split,
                    expand,
                    name == "direct",
                    fixed_bytes=name == "expanded_capped",
                )
        owners.append(plans)
        graph, r = capture(groups, plans, share, name == "direct")
        graphs.append((graph, r))
        if name != "direct":
            expected_rows = sum(
                min(entry["distinct"], plans[2].budget)
                for entry in layers
                if not share or entry["layer"] in INDEX_SOURCES
            )
            assert r["staged_bytes"] == expected_rows * 288
        records[name] = dict(
            group_heads=heads, split_rows=split, expand=expand, shared=share, **r
        )
    for graph, _ in graphs:
        graph.replay()
    for i in range(10):
        for graph, r in reversed(graphs) if i % 2 else graphs:
            r["round_us"].append(round(measure(graph, 4), 2))
    for r in records.values():
        r["median_us"] = round(statistics.median(r["round_us"]), 2)
    return dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        revision=REV,
        tokens=n,
        queries=t,
        seed="17+layer",
        inputs="synthetic per-layer hidden states",
        scope="40 sparse attention calls including routing and gather, excluding projections and indexing",
        window=128,
        compressed_topk=512,
        replays_per_round=4,
        layers=layers,
        results=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=DEFAULT)
    p.add_argument(
        "--tokens", type=int, choices=[4096, 8192, 16384, 32768, 131072], default=32768
    )
    p.add_argument("--queries", type=int, choices=[1, 4], default=4)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(run(args.cache, args.tokens, args.queries), indent=2))
