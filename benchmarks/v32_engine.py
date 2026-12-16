"""Run the same V3.2 physical-row call as vLLM 0.32's SM120 sparse backend."""

import hashlib
from importlib.metadata import version
import statistics
import torch
import torch.nn.functional as F

from tiered_attn import TieredMLA
from benchmarks.replay import measure


def compare(q, rows, ids, scale, ref, revision):
    from vllm.utils.flashinfer import (
        flashinfer_trtllm_batch_decode_with_kv_cache_mla as engine,
    )

    b, heads, _ = q.shape
    k = ids.size(1)
    hot = 512
    budget = min(ids.numel(), len(rows) - hot)
    cold = rows[hot:].cpu().pin_memory()
    plan = TieredMLA(rows[:hot], cold, b, heads, k, budget, scale=scale, policy="first")
    # Reserve one contiguous region so remapped physical IDs directly address 64-row pages.
    combined = torch.zeros(hot + budget, 656, dtype=torch.uint8, device=q.device)
    combined[:hot].copy_(rows[:hot])
    assert len(combined) % 64 == 0 and len(rows) % 64 == 0
    workspace = torch.zeros(394 << 20, device=q.device, dtype=torch.uint8)
    output = torch.empty(b, 1, heads, 512, device=q.device, dtype=q.dtype)
    stream = torch.cuda.current_stream()

    def call(kind):
        if kind == "local-full":
            return plan(q, ids)[0]
        if kind == "resident":
            pool, indices = rows, ids
        else:
            pool = combined
            indices = plan._route(ids, stream.cuda_stream, combined[hot:])
        return engine(
            query=q[:, None],
            kv_cache=pool.view(-1, 1, 64, 656),
            workspace_buffer=workspace,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            block_tables=indices.view(b, 1, k),
            seq_lens=None,
            max_seq_len=k,
            out=output,
            bmm1_scale=scale,
            bmm2_scale=1.0,
            sparse_mla_top_k=k,
            kv_scale_format="pow2_fp32",
        ).squeeze(1)

    results = {}
    graphs = {}
    for kind in ["resident", "host-full", "local-full"]:
        for _ in range(4):
            call(kind)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = call(kind)
        graphs[kind] = graph
        graph.replay()
        got = result.float().clone()
        if kind == "resident":
            baseline = got.clone()
        if kind == "host-full":
            assert (
                plan.stats[3].item() == 0
                and plan.stats[2].item() == (ids >= hot).sum().item()
            )
            assert (combined[plan.tags.long().view_as(ids)] == rows[ids.long()]).all()
            torch.testing.assert_close(got, baseline, atol=0, rtol=0)
        cosine = F.cosine_similarity(got, ref, dim=-1)
        if not torch.isfinite(cosine).all() or cosine.min() < 0.99:
            raise ValueError(f"{kind} minimum cosine {cosine.min().item()}")
        results[kind] = dict(
            round_us=[],
            min_cosine=cosine.min().item(),
            max_abs=(got - ref).abs().max().item(),
            relative_l2=((got - ref).norm() / ref.norm()).item(),
        )
    # Force a new set of physical rows and query values into the same graphs.
    # Compare after restoring the original inputs too, to catch stale staging.
    original_q, original_ids = q.clone(), ids.clone()
    for changed in (True, False):
        q.copy_(-original_q if changed else original_q)
        ids.copy_((original_ids + 701) % len(rows) if changed else original_ids)
        graphs["resident"].replay()
        expected = output.clone()
        graphs["host-full"].replay()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        if changed:
            assert not torch.equal(output[:, 0].float(), baseline)
    for graph in graphs.values():
        for _ in range(5):
            graph.replay()
    for i in range(10):
        for kind in reversed(graphs) if i % 2 else graphs:
            results[kind]["round_us"].append(round(measure(graphs[kind], 20), 2))
    for rec in results.values():
        rec["median_us"] = round(statistics.median(rec["round_us"]), 2)
    return dict(
        mutated_graph_checked=True,
        vllm=version("vllm"),
        flashinfer=version("flashinfer-python"),
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        revision=revision,
        tokens=len(rows),
        hot=hot,
        budget=budget,
        stats=plan.stats.tolist(),
        index_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        results=results,
    )
