"""V4.1-Flash source layer 2. Checkpoint attention weights, synthetic hidden states."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from benchmarks.replay import capture, measure
from benchmarks.v32_layer import read
from tiered_attn import TieredV41

REV = "314113f8a7dadb388215396ba5fbee2c610a04d6"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/{REV}/model-00005-of-00048.safetensors"
BF, E4 = torch.bfloat16, torch.float8_e4m3fn


def weights(cache):
    cache.mkdir(exist_ok=True, parents=True)
    base = 259104
    ranges = [
        (
            "head",
            0,
            base + 256,
            "b8185dae8d9ebbdda33a898c2fcedc757caaa479687687c9a73f8b434cec17b6",
        ),
        (
            "bf",
            base + 3935704,
            base + 14885080,
            "5c0721215070cfeaae9cb4316eb35a47c943f786aec8ef3b4e53b85a3612872f",
        ),
        (
            "scales",
            base + 18837720,
            base + 18966488,
            "6da5174c59110491159a3fd88be7fc1639e2b86ad5af869092395c2627a21fa9",
        ),
        (
            "weights",
            base + 443674328,
            base + 575532760,
            "5fd66b4637917550e99e95d46670f5e755e26345d7db7c4949109aadbd99ff2f",
        ),
    ]
    parts = [(a, b, read(cache, key, a, b, h, URL)) for key, a, b, h in ranges]
    header = json.loads(parts[0][2][8:base])
    result = {}
    for key, d in header.items():
        if not key.startswith("layers.2.attn."):
            continue
        lo, hi = [base + v for v in d["data_offsets"]]
        a, b, buf = next(part for part in parts if part[0] <= lo and hi <= part[1])
        dtype = {
            "F8_E4M3": E4,
            "F8_E8M0": torch.uint8,
            "BF16": BF,
            "F32": torch.float32,
        }[d["dtype"]]
        v = (
            torch.frombuffer(
                buf, dtype=dtype, offset=lo - a, count=math.prod(d["shape"])
            )
            .reshape(d["shape"])
            .cuda()
        )
        result[key.removeprefix("layers.2.attn.")] = v
    return dequantize(result)


def dequantize(result):
    for key, scale in list(result.items()):
        if key.endswith(".scale"):
            w = key.removesuffix(".scale") + ".weight"
            result[w] = (
                result[w].float()
                * torch.exp2(scale.float() - 127)
                .repeat_interleave(32, 0)
                .repeat_interleave(32, 1)
            ).to(BF)
    return result


def rope(x, pos, inverse=False, window_only=False):
    # Interleaved pairs, theta 160000, training length 65536, YaRN factor 16.
    i = torch.arange(32, device=x.device)

    def band(rotations):
        return 32 * math.log(65536 / (2 * math.pi * rotations)) / math.log(160000)

    lo, hi = math.floor(band(32)), math.ceil(band(1))
    f = (1 - 15 / 16 * ((i - lo) / (hi - lo)).clamp(0, 1)) * 160000.0 ** (
        -i.float() / 32
    )
    if window_only:
        f = 10000.0 ** (-i.float() / 32)
    theta = pos.float()[:, None] * f
    z = torch.polar(torch.ones_like(theta), -theta if inverse else theta)
    if x.ndim == 3:
        z = z[:, None]
    y = torch.view_as_complex(
        x[..., -64:].float().contiguous().view(*x.shape[:-1], 32, 2)
    )
    return torch.cat(
        (x[..., :-64], torch.view_as_real(y * z).flatten(-2).to(x.dtype)), -1
    )


def fp8(x):
    a = x.float().unflatten(-1, (-1, 32))
    exp = torch.ceil(torch.log2(a.abs().amax(-1).clamp_min(1e-8) / 448)).clamp(
        -126, 127
    )
    scale = torch.exp2(exp).unsqueeze(-1)
    codes = (a / scale).clamp(-448, 448).to(E4)
    raw = torch.cat([codes.flatten(-2).view(torch.uint8), (exp + 127).byte()], -1)
    return raw, (codes.float() * scale).flatten(-2)


def fp4(x, group):
    a = x.float().unflatten(-1, (-1, group))
    maximum = a.abs().amax(-1).clamp_min(1e-8)
    if group == 16:
        scales = (maximum / 6).clamp(2**-9, 448).to(E4)
        s = scales.float()
    else:
        s = torch.exp2(torch.ceil(torch.log2(maximum / 6)))
    # E2M1 nearest, ties to even. Low nibble first.
    vals = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    norm = a.abs() / s.unsqueeze(-1)
    edges = (vals[1:] + vals[:-1]) / 2
    codes = torch.bucketize(norm, edges)
    codes += (
        (codes % 2 == 1) & (codes < 7) & (norm == edges[codes.clamp_max(6)])
    ).long()
    deq = vals[codes] * a.sign() * s.unsqueeze(-1)
    if group != 16:
        return None, deq.flatten(-2)
    code = (codes + 8 * (a < 0)).byte().flatten(-2)
    packed = code[..., ::2] | (code[..., 1::2] << 4)
    return torch.cat([packed, scales.view(torch.uint8)], -1), deq.flatten(-2)


def fixture(w, n):
    def linear(x, key):
        return F.linear(x.float(), w[key + ".weight"].float()).to(BF)

    def norm(x, key):
        return F.rms_norm(
            x.float(), (x.shape[-1],), w[key + ".weight"].float(), 1e-20
        ).to(BF)

    x = torch.randn(n, 5120, device="cuda", dtype=BF)
    pos = torch.arange(n, device=x.device)
    ends = pos[-4:]
    qr = norm(linear(x[ends], "wq_a"), "q_norm")
    q = rope(linear(qr, "wq_b").view(4, 64, 512), ends)
    raw = norm(linear(x[-131:], "wkv"), "kv_norm")
    window, win = fp8(rope(raw, pos[-131:]))
    # Pairwise encoder compression, with a separate gate for each latent component.
    score = F.linear(x.float(), w["compressor.wgate.weight"].float()).view(-1, 2, 512)
    pair = F.linear(x.float(), w["compressor.wkv.weight"].float()).view(-1, 2, 512)
    latent = norm((pair * score.softmax(1)).sum(1).to(BF), "compressor.norm")
    k = norm(linear(latent, "indexer.wk"), "indexer.k_norm")
    _, ik = fp4(rope(k, pos[::2]), 32)
    _, iq = fp4(rope(linear(qr, "indexer.wq_b").view(4, 32, 128), ends), 32)
    head = linear(x[ends], "indexer.weights_proj").float() / math.sqrt(128 * 32)
    scores = ((iq @ ik.T).relu() * head.unsqueeze(-1)).sum(1)
    scores.masked_fill_(pos[1::2] > ends[:, None], -math.inf)
    selected = scores.topk(512).indices.sort(-1).values
    assert (selected * 2 + 1 <= ends[:, None]).all()
    compressed, cold = fp4(rope(latent, pos[::2]), 16)
    local = torch.arange(4, device=x.device)[:, None] + pos[:128]
    ids = torch.cat([local, selected + len(win)], -1).int()
    return q, ids, window, compressed, torch.cat([win, cold]), ends


@torch.inference_mode()
def run(cache, n):
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = weights(cache)
    q, ids, window, compressed, kv, ends = fixture(w, n)
    sink = w["attn_sink"]
    values = kv[ids.long()]
    logits = (q.float() @ values.transpose(1, 2)) / math.sqrt(512)
    logits = torch.cat([logits, sink[None, :, None].expand(len(q), -1, -1)], -1)
    ref = logits.softmax(-1)[..., :-1] @ values
    ref_lse = logits.logsumexp(-1)

    def project(y):
        x = rope(y.to(BF), ends, True).reshape(4, 8, -1)
        _, a = fp8(x)
        o = torch.einsum("bgd,grd->bgr", a, w["wo_a.weight"].float().view(8, 1024, -1))
        return F.linear(o.flatten(1), w["wo_b.weight"].float())

    reference = project(ref)
    plans = []
    graphs = []
    records = []
    host = compressed.cpu().pin_memory()
    for policy, budget in [
        ("direct", 0),
        ("first", 128),
        ("fanout", 128),
        ("fanout", 512),
        ("full", min(len(host), 2048)),
    ]:
        plan = TieredV41(
            window,
            host,
            4,
            64,
            640,
            budget,
            sink=sink,
            policy="first" if policy == "full" else policy,
        )
        plans.append(plan)
        graph = capture(plan, q, ids)
        graphs.append(graph)
        graph.replay()
        torch.testing.assert_close(plan.out, ref, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(plan.lse, ref_lse, rtol=3e-5, atol=3e-5)
        projected = project(plan.out)
        records.append(
            dict(
                policy=policy,
                budget=budget,
                stats=plan.stats.tolist(),
                max_abs_latent=(plan.out - ref).abs().max().item(),
                max_abs_lse=(plan.lse - ref_lse).abs().max().item(),
                projected_cosine_min=F.cosine_similarity(projected, reference)
                .min()
                .item(),
                round_us=[],
            )
        )
    for i in range(10):
        pairs = list(zip(graphs, records))
        for graph, record in reversed(pairs) if i % 2 else pairs:
            record["round_us"].append(round(measure(graph, 20), 2))
    for r in records:
        r["median_us"] = round(statistics.median(r["round_us"]), 2)
    return dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        revision=REV,
        tokens=n,
        layer=2,
        seed=17,
        inputs="synthetic hidden states",
        window=128,
        compressed_topk=512,
        distinct_compressed=int(ids[:, 128:].unique().numel()),
        index_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        results=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "tiered_attn" / REV
    )
    p.add_argument("--tokens", type=int, choices=[4096, 8192, 16384], default=4096)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(run(args.cache, args.tokens), indent=2))
