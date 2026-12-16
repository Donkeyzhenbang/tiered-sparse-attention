"""DeepSeek-V2-Lite-Chat layer 0 with pinned weights. No remote model code."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from tiered_attn import TieredMLA

REV = "85864749cd611b4353ce1decdb286193298f64c7"
URL = f"https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/resolve/{REV}/model-00001-of-000004.safetensors"
# Closed byte ranges derived from the safetensors header for this revision.
RANGES = {
    "attn": (
        973513456,
        1001039599,
        "c77d34e260747f541350e5297a24a6327b46cdc02c515cf80d9b426ec363c915",
    ),
    "norm": (
        839025392,
        839029487,
        "f581a5254a3432915d7d3e2904cf958c5ec2357ae643fc9f7315c7b393a5723a",
    ),
    "bos": (
        829194992,
        829199087,
        "b0f6147cec2729d38f64568781abbb935cd3330759ea810f19b5801a0199d1d8",
    ),
    "embed": (
        419594992,
        421692143,
        "f60aae460c076e90c64a34d33e68377777e8425efc2e90b1df325176a90ee403",
    ),
}
bf = torch.bfloat16


def load(directory, name):
    import requests

    path = directory / (name + ".bin")
    lo, hi, digest = RANGES[name]
    if not path.exists():
        with requests.get(
            URL, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(12, 90)
        ) as r:
            r.raise_for_status()
            if r.status_code != 206 or not r.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {lo}-{hi}/"):
                raise RuntimeError("range support required")
            data = r.content
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected weights for {name}")
    if not path.exists():
        path.write_bytes(data)
    return torch.frombuffer(bytearray(data), dtype=bf).cuda()


def rms(x, weight):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(bf) * weight


def rotary(x, positions):
    # YaRN for V2-Lite-Chat, with equal mscale and mscale_all_dim.
    j = torch.arange(32, device=x.device, dtype=torch.float32)

    def edge(rotations):
        return 32 * math.log(4096 / (math.tau * rotations)) / math.log(10000)

    low = math.floor(edge(32))
    high = math.ceil(edge(1))
    mix = ((j - low) / (high - low)).clamp(0, 1)
    freq = 10000 ** (-j / 32) * (1 - mix + mix / 40)
    angles = positions[:, None, None].float() * freq
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = angles.cos().to(bf), angles.sin().to(bf)
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1)


def relative(got, want):
    return float((got - want).norm() / want.norm().clamp_min(1e-12))


@torch.inference_mode()
def run(directory, n):
    directory.mkdir(parents=True, exist_ok=True)
    w = load(directory, "attn")
    ln, a, b, o, qw = w.split([512, 576 * 2048, 4096 * 512, 2048 * 2048, 3072 * 2048])
    uk, uv = b.view(16, 256, 512).chunk(2, dim=1)
    emb = load(directory, "embed").view(-1, 2048)
    # Tokenizer IDs of "1+2=3\n3+4=7\n" (without special tokens).
    seq = torch.tensor(
        [16, 10, 17, 28, 18, 185, 18, 10, 19, 28, 22, 185], device="cuda"
    )
    text = emb[seq.repeat((n + 11) // 12)[: n - 1]]
    x = rms(torch.cat([load(directory, "bos")[None], text]), load(directory, "norm"))
    raw = F.linear(x, a.view(576, 2048))
    c = rms(raw[:, :512], ln)
    pos = torch.arange(n, device=x.device)
    rope = rotary(raw[:, None, 512:], pos).squeeze(1)
    kv = torch.cat([c, rope], dim=1)
    ends = torch.tensor([31, 128, n // 2, n - 1], device=x.device)
    q = F.linear(x[ends], qw.view(3072, 2048)).view(-1, 16, 192)
    qrot = rotary(q[:, :, 128:], ends)
    qlatent = torch.einsum("bhd,hdr->bhr", q[:, :, :128], uk)
    query = torch.cat([qlatent, qrot], -1).contiguous()
    scale = (1 + 0.1 * 0.707 * math.log(40)) ** 2 / math.sqrt(192)
    ids = torch.where(pos[None] <= ends[:, None], pos[None], -1).int()
    # FP32 oracle with the same absorbed BF16 input.
    mask = ids[:, None] < 0
    logits = (query.float() @ kv.float().T * scale).masked_fill(mask, -math.inf)
    oracle = logits.softmax(-1) @ c.float()
    # Independent expansion avoids the absorbed Q projection altogether.
    expanded = F.linear(c, b.view(4096, 512)).view(n, 16, 256)
    keys, values = expanded.chunk(2, dim=-1)
    scores = torch.einsum("bhd,khd->bhk", q[:, :, :128].float(), keys.float())
    scores += qrot.float() @ rope.float().T
    probabilities = (scores * scale).masked_fill(mask, -math.inf).softmax(-1)
    exact_v = torch.einsum("bhk,khd->bhd", probabilities, values.float())
    output_weight = o.view(2048, 2048)
    expanded_o = F.linear(exact_v.flatten(1).to(bf), output_weight).float()
    results = []
    for budget in [0, 16, 128, n - 16]:
        plan = TieredMLA(
            kv[:16], kv[16:].cpu().pin_memory(), len(ends), 16, n, budget, scale=scale
        )
        latent, lse = plan(query, ids)
        torch.testing.assert_close(latent, oracle, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(lse, logits.logsumexp(-1), atol=2e-5, rtol=2e-5)
        val = torch.einsum("bhr,hdr->bhd", latent.to(bf), uv)
        projected = F.linear(val.flatten(1), output_weight).float()
        results.append(
            dict(
                budget=budget,
                stats=plan.stats.tolist(),
                max_abs_latent=float((latent - oracle).abs().max()),
                max_abs_lse=float((lse - logits.logsumexp(-1)).abs().max()),
                projected_relative_l2_vs_expanded=relative(projected, expanded_o),
                projected_cosine_min=float(
                    F.cosine_similarity(projected, expanded_o).min()
                ),
            )
        )
    return dict(
        revision=REV,
        layer=0,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        tokens=n,
        query_positions=ends.tolist(),
        scale=scale,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache" / "tiered_attn" / REV
    )
    parser.add_argument(
        "--tokens", type=int, default=2048, choices=[512, 2048, 4096, 8192]
    )
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    print(json.dumps(run(args.cache, args.tokens), indent=2))
