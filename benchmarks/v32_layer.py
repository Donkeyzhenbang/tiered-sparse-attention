"""DeepSeek-V3.2 layer-0 sparse decode. Pinned weights, synthetic token IDs."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from tiered_attn import TieredMLA
from benchmarks.replay import capture, measure

REV = "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V3.2/resolve/{REV}/model-00001-of-000163.safetensors"
bf = torch.bfloat16
fp8 = torch.float8_e4m3fn


def read(cache, name, start, stop, digest, url=URL):
    import requests
    from requests.adapters import HTTPAdapter

    path = cache / (name + ".bin")
    if path.exists():
        raw = path.read_bytes()
    else:
        chunks = []
        with requests.Session() as http:
            http.mount("https://", HTTPAdapter(max_retries=3))
            for lo in range(start, stop, 8 << 20):
                hi = min(stop, lo + (8 << 20)) - 1
                with http.get(
                    url,
                    headers={"Range": f"bytes={lo}-{hi}"},
                    timeout=(15, 90),
                    stream=True,
                ) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {lo}-{hi}/"):
                        raise ValueError("byte range not honored")
                    chunks.append(r.content)
        raw = b"".join(chunks)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected data for {name}")
    if not path.exists():
        path.write_bytes(raw)
    return bytearray(raw)


def weights(cache):
    cache.mkdir(exist_ok=True, parents=True)
    header = read(
        cache,
        "header",
        0,
        262144,
        "f631c46ca068831078b6abc1f691f8af3befc19eb8c3a98dc56e1350084c59e8",
    )
    offset = 8 + int.from_bytes(header[:8], "little")
    meta = json.loads(header[8:offset])
    start = 1853358080
    raw = read(
        cache,
        "attention",
        offset + start,
        offset + 2054939584,
        "7919c4395ef297d1ffddbe255d5e7e491a0bf0712d735c9011bded390dc98ca7",
    )
    emb = read(
        cache,
        "tokens",
        offset,
        offset + 512 * 14336,
        "d2de152e5d7bfad840bf89c9a11e974b29f5835e12e4ae8389050ad15193caaf",
    )
    norm = read(
        cache,
        "norm",
        offset + 2451398080,
        offset + 2451426752,
        "3059414829183001a1dfbcad2f7d26847b7fe775251f36a0b5b23870f13c3d70",
    )
    result = {
        "input": torch.frombuffer(norm, dtype=torch.float32).cuda(),
        "embed": torch.frombuffer(emb, dtype=bf).view(-1, 7168).cuda(),
    }
    prefix = "model.layers.0.self_attn."
    for key, item in meta.items():
        if key.startswith(prefix):
            dtype = {"BF16": bf, "F32": torch.float32, "F8_E4M3": fp8}[item["dtype"]]
            x = torch.frombuffer(
                raw,
                dtype=dtype,
                count=math.prod(item["shape"]),
                offset=item["data_offsets"][0] - start,
            )
            result[key[len(prefix) :]] = x.view(item["shape"]).cuda()
    return result


def quant(x):
    tile = x.float().unflatten(-1, (-1, 128))
    scales = torch.exp2((tile.abs().amax(-1).clamp_min(1e-4) / 448).log2().ceil())
    data = (tile / scales.unsqueeze(-1)).clamp(-448, 448).to(fp8)
    return data.flatten(-2), scales, (data.float() * scales.unsqueeze(-1)).flatten(-2)


def matrix(w, name):
    weight = w[name + ".weight"]
    inv = w[name + ".weight_scale_inv"]
    return weight.float() * inv.repeat_interleave(128, 0)[
        : len(weight)
    ].repeat_interleave(128, 1)


def project(x, w, name):
    return F.linear(quant(x)[2], matrix(w, name)).to(bf)


def rotary(x, pos, *, interleaved):
    def edge(r):
        return 32 * math.log(4096 / (math.tau * r)) / math.log(10000)

    low, high = math.floor(edge(32)), math.ceil(edge(1))
    j = torch.arange(32, dtype=torch.float32, device=x.device)
    blend = ((j - low) / (high - low)).clamp(0, 1)
    phase = pos[:, None, None] * (10000 ** (-j / 32) * (1 - blend + blend / 40))
    c, s = phase.cos(), phase.sin()
    a, b = (x[..., ::2], x[..., 1::2]) if interleaved else x.chunk(2, -1)
    pair = (a * c - b * s, b * c + a * s)
    return (
        torch.stack(pair, -1).flatten(-2) if interleaved else torch.cat(pair, -1)
    ).to(bf)


def hadamard(x):
    m = torch.ones((1, 1), device=x.device)
    for _ in range(7):
        m = torch.cat((torch.cat((m, m), 1), torch.cat((m, -m), 1)), 0)
    return quant((x.float() @ m / math.sqrt(128)).to(bf))[2]


def select(x, qr, w, pos, ends):
    q = project(qr, w, "indexer.wq_b").view(-1, 64, 128)
    k = project(x, w, "indexer.wk")
    k = F.layer_norm(
        k.float(), (128,), w["indexer.k_norm.weight"], w["indexer.k_norm.bias"], 1e-6
    ).to(bf)[:, None]

    def transform(a, t):
        rot = rotary(a[..., :64], t, interleaved=False)
        return hadamard(torch.cat((rot, a[..., 64:]), -1))

    similarity = transform(q, ends) @ transform(k, pos).squeeze(1).T
    scores = F.linear(
        x[ends].float(), w["indexer.weights_proj.weight"].float()
    ) / math.sqrt(64 * 128)
    importance = (similarity.relu() * scores[..., None]).sum(1)
    importance.masked_fill_(pos[None] > ends[:, None], -math.inf)
    return importance.topk(2048).indices.int()


def rms(x, w):
    return F.rms_norm(x.float(), (x.size(-1),), w, eps=1e-6).to(bf)


@torch.inference_mode()
def run(cache, n, sweep=False, engine=False):
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = weights(cache)
    pos = torch.arange(n, device="cuda")
    ends = pos[-4:]
    token_ids = torch.randint(16, 512, (n,), device="cuda")
    token_ids[0] = 0
    x = rms(w["embed"][token_ids], w["input"])
    qr = rms(project(x[ends], w, "q_a_proj"), w["q_a_layernorm.weight"])
    ids = select(x, qr, w, pos, ends)
    assert (ids <= ends[:, None]).all() and all(
        row.unique().numel() == 2048 for row in ids
    )
    q = project(qr, w, "q_b_proj").view(-1, 128, 192)
    uk, uv = matrix(w, "kv_b_proj").to(bf).view(128, 256, 512).chunk(2, 1)
    qlatent = torch.einsum("bhd,hdr->bhr", q[..., :128], uk)
    query = torch.cat(
        [qlatent, rotary(q[..., 128:], ends, interleaved=True)], -1
    ).contiguous()
    raw = project(x, w, "kv_a_proj_with_mqa")
    data, scales, c = quant(rms(raw[:, :512], w["kv_a_layernorm.weight"]))
    rope = rotary(raw[:, None, 512:], pos, interleaved=True).squeeze(1).contiguous()
    packed = torch.cat(
        (data.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)), -1
    )
    scale = (1 + 0.1 * math.log(40)) ** 2 / math.sqrt(192)
    # Independent dense recomputation on the device, masking by indexer output.
    logits = (qlatent.float() @ c.T + query[..., 512:].float() @ rope.float().T) * scale
    mask = torch.ones((len(ends), n), dtype=torch.bool, device=x.device)
    mask.scatter_(1, ids.long(), False)
    logits.masked_fill_(mask[:, None], -math.inf)
    ref = logits.softmax(-1) @ c
    ref_lse = logits.logsumexp(-1)

    def finish(latent):
        value = torch.einsum("bhr,hdr->bhd", latent.to(bf), uv).flatten(1)
        return project(value, w, "o_proj").float()

    ref_o = finish(ref)
    if engine:
        from benchmarks.v32_engine import compare

        return compare(query, packed, ids, scale, ref, REV)
    hot = packed[:512]
    cold = packed[512:].cpu().pin_memory()
    results = []
    plans = []
    graphs = []
    full = min(n - 512, ids.numel())
    extra = (
        [(policy, b) for b in (1024, 2048, 3072) for policy in ("first", "fanout")]
        if sweep
        else []
    )
    for policy, budget in [
        ("device", 0),
        ("direct", 0),
        ("first", 128),
        ("fanout", 128),
        ("fanout", 512),
        *extra,
        ("full", full),
    ]:
        plan = TieredMLA(
            packed if policy == "device" else hot,
            cold[:0] if policy == "device" else cold,
            len(ends),
            128,
            2048,
            budget,
            scale=scale,
            policy="first" if policy in ("first", "full") else "fanout",
        )
        plans.append(plan)
        graphs.append(capture(plan, query, ids))
        graphs[-1].replay()
        torch.testing.assert_close(plan.out, ref, atol=1e-4, rtol=1e-4)
        out, lse = plan(query, ids)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(lse, ref_lse, atol=3e-5, rtol=3e-5)
        projected = finish(out)
        results.append(
            dict(
                policy=policy,
                budget=budget,
                plan_bytes=plan.workspace_bytes,
                round_us=[],
                stats=plan.stats.tolist(),
                max_abs_latent=float((out - ref).abs().max()),
                max_abs_lse=float((lse - ref_lse).abs().max()),
                projected_cosine_min=float(F.cosine_similarity(projected, ref_o).min()),
                projected_relative_l2=float((projected - ref_o).norm() / ref_o.norm()),
            )
        )
    for r in range(10):
        pairs = list(zip(graphs, results))
        for graph, record in reversed(pairs) if r % 2 else pairs:
            record["round_us"].append(round(measure(graph, 20), 2))
    for record in results:
        record["median_us"] = round(statistics.median(record["round_us"]), 2)
    return dict(
        replays_per_round=20,
        revision=REV,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        layer=0,
        tokens=n,
        query_positions=ends.tolist(),
        topk=2048,
        hot_rows=len(hot),
        seed=17,
        token_source="synthetic IDs",
        scale=scale,
        index_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "tiered_attn" / REV
    )
    parser.add_argument("--tokens", type=int, default=4096, choices=[4096, 8192, 16384])
    parser.add_argument(
        "--sweep", action="store_true", help="compare larger fixed staging budgets"
    )
    parser.add_argument(
        "--engine",
        action="store_true",
        help="benchmark vLLM's FlashInfer call on SM120",
    )
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        print(
            json.dumps(run(args.cache, args.tokens, args.sweep, args.engine), indent=2)
        )
