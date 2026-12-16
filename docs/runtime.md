# Runtime guide

Run the examples from the repository root. See also [DeepSeek experiments on RTX PRO 6000](pro6000.md).

## Run locally

Use Linux or WSL2 with a CUDA-enabled PyTorch installation, a GPU with mapped pinned host memory, and an `nvcc` on PATH that supports the GPU architecture. The first plan compiles the packaged CUDA source into a shared library under the user's cache directory. Construct and warm up the plan outside graph capture.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests
python -m benchmarks.replay --seed 42
```

```python
import torch
from tiered_attn import TieredAttention

bf = torch.bfloat16
hot = torch.randn(4, 2, 64, dtype=bf, device="cuda")
cold = torch.randn(16, 2, 64, dtype=bf, pin_memory=True)
q = torch.randn(2, 8, 64, dtype=bf, device="cuda")
ids = torch.tensor([[0, 4, 9, -1], [2, 4, 7, 8]], dtype=torch.int32, device="cuda")

plan = TieredAttention(hot, cold, batch=2, heads=8, topk=4, budget=1)
out, lse = plan(q, ids)
# Reading diagnostics on the CPU synchronizes. Keep this outside the hot path.
assert plan.admitted.tolist() == [0]       # global ID 4 = cold row 0
assert plan.stats.tolist() == [4, 5, 2, 0]
```

### Contract

- Each query has H heads sharing one KV head. Q is BF16 `[B,H,D]`, D is 64 or 128. Both KV pools are BF16 `[rows,2,D]` with K then V. All tensors are contiguous, 16-byte aligned and inference only. Use finite inputs within FP32 accumulation range.
- A caller supplies GPU int32 IDs `[B,K]` after indexing and masking. IDs enumerate hot rows followed by cold rows. Padding is -1. Other invalid values are masked and counted. Shared physical IDs must refer to identical content. The caller owns residency, access control and any page translation.
- Outputs are FP32 `[B,H,D]` and natural-log LSE `[B,H]`, with scale 1/√D. All-masked rows give zero and −∞. Plan-owned buffers are reused. Clone results before overwriting them.
- Reuse one plan serially on the current device and stream. Keep the plan, inputs and host storage alive until queued work finishes. For graph replay keep all addresses fixed, copy new Q and IDs into captured buffers, and wait for prior reads before modifying host rows. See [changing-input graph tests](../tests/test_runtime.py).
- `plan.stats` holds unique cold rows, cold occurrences, occurrences served by staging, and invalid IDs. Direct mode skips counting the first three. `plan.admitted` contains cold offsets or -1. `plan.workspace_bytes` includes persistent tensors and outputs, excluding input pools, PyTorch allocator overhead and graph state.

## Execution

1. **Count.** Classify references and count by physical cold ID in an open-addressed GPU hash table. Scratch scales with B × K, independent of host pool size.
2. **Admit.** For a row selected f times, direct mode requests the row f × ceil(H/G) times because each group of G heads shares a tile. The default G rounds H up to a power of two and clamps it to [8, 64]. Pass `group_heads=8` to reproduce the original grouping. Staging requests it once. A frequency histogram and descending scan assign slots to the rows with the largest positive savings. Ties use atomic reservation. This model counts logical row reads. Cache effects, bus transactions and selection overhead can change the measured latency.
3. **Gather and attend.** Remap IDs in their original order. A warp gathers each admitted row. A single-stream split attention kernel selects GPU, staged or mapped host addresses, shares tiles across heads and computes online softmax in FP32. A final reduction merges 128-reference splits. Overflow of the staging budget always falls back to direct reads.

This prototype studies **within-step** reuse. The caller manages cross-step caching. It implements sparse MQA and compressed MLA decode. SSD/RDMA, backward and multi-GPU execution are outside this release.

## DeepSeek MLA decode

`TieredMLA(hot, cold, batch, heads, topk, budget, scale=layer_scale)` accepts contiguous post-RoPE cache rows. Pass the effective layer softmax scale, including any YaRN adjustment. The interface expects absorbed BF16 queries [B,H,576], with 512 latent and 64 rotary entries. The rotary component contributes to the logits only. The FP32 [B,H,512] result precedes the per-head value up-projection. The second result is natural-log LSE.

| Row format | Hot and cold shape | Content |
|---|---|---|
| [V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json) BF16 | [rows,576] | 512 latent + 64 rotary |
| [V3.2 inline](https://github.com/flashinfer-ai/flashinfer/blob/main/tests/attention/sparse_mla_test_utils.py) uint8 | [rows,656] | 512 E4M3 bytes + four FP32 scales for groups of 128 + 64 BF16 rotary entries |

The caller supplies logical selections as physical IDs. For dense MLA pass every valid position, with padding beyond the current length. For sparse decode use the model indexer's selections. Supported group sizes are 8, 16 and 32. The [CUDA implementation](../tiered_attn/mla.cuh) shares staging, routing and reduction with the MQA path. [Tests](../tests/test_mla.py) cover an expanded K/V projection, post-quantization reference, empty rows, changing graph inputs and 128 heads × 2,048 references. These checks use synthetic tensors. A model's indexer, tokenizer, quality and server behavior require separate evaluation.

### Real weights and paged serving

[Reproduce the layer test and run the experimental vLLM bridge](serving.md). The local [V2-Lite-Chat layer 0 results](../benchmarks/results/v2) use published weights, three context lengths and four staging budgets. The [V3.2 layer 0 fixture](serving.md#reproduce-v32-sparse-selections) uses checkpoint indexer weights with synthetic token IDs, 128 heads and 2,048 selected positions. Full deduplicated staging was the fastest host-backed path in all three contexts. The serving bridge retains a full device KV cache for native prefill and comparison. The repository does not claim end-to-end validation or net server memory savings from this layer test.

### V4.1 mixed KV

`TieredV41(window, compressed, batch, heads, topk, budget, sink=sink)` accepts a contiguous CUDA `uint8[rows,528]` window, pinned CPU `uint8[rows,288]` compressed rows and a finite CUDA FP32 natural-log sink vector of length `heads`. Call the plan with BF16 post-RoPE queries of shape `[batch,heads,512]` and int32 physical IDs of shape `[batch,topk]`. IDs count the window first. The output is a pair of tensors containing FP32 attention values and sink-inclusive natural-log LSE. Apply inverse RoPE and the output projection separately. See the [mixed-layout fixture](../benchmarks/v41_layer.py).

#### Sharing V4.1 rows across layers

When consecutive layers use the same compressed pool **and the same selected positions**, build the route once. Supply fresh queries, window values and sink logits for each layer. Each call overwrites the output, LSE and partial buffers. Consume the result immediately or clone it.

```python
from tiered_attn import TieredV41

# T consecutive queries, 128 local positions and 512 compressed positions.
plan = TieredV41(window, compressed, T, 64, 640, min(T * 512, len(compressed)),
                 sink=sink, policy="first", group_heads=16,
                 split_rows=16 if T == 1 else 32, expand=True)
with plan.share(ids) as attend:
    for q_i, window_i, sink_i in layers_in_group:
        out, lse = attend(q_i, window_i, sink_i)
        consume(out, lse)
```

Use one stream. Keep IDs, the row numbering of the window and the compressed pool fixed throughout the scope. In V4.1-Flash, reopen it at 2, 8, 14, 20, 24, 28, 32 and 36, even though the last five groups read the same pool. Open fresh scopes each step. CUDA Graph capture records the routing and gather kernels, so replay reads current data at stable addresses. Synchronize before changing any pinned rows that the GPU may still read.

- `split_rows` sets the rows per partial reduction (16, 32, 64 or 128, default 128). Smaller splits launch more blocks and increase FP32 partial storage.
- `expand=True` decodes admitted E2M1 rows with E4M3 scales into BF16 during gather. It uses 1,024 bytes per slot versus 288 by default. Unadmitted rows still use the packed direct path. The persistent host cache stays packed.
- Shared fanout considers singleton rows because the next layer can reuse them. For a full-size stage, `policy="first"` avoids histogram ranking.

[Reproduce the 40-layer comparison](v41.md).

## Cross-head reuse

The CUDA kernel now lets one warp maintain up to eight independent online softmax states while sharing a single KV tile. A CTA reuses a row across up to 64 heads. Admission uses the actual number of groups, so singleton rows are skipped when the group covers every head. Unstaged rows are streamed in 32-row shared-memory tiles.

[Matched trials](../benchmarks/results/grouping) on the RTX 4060 Ti with B=16, H=64, K=2048, D=128 and 128 slots. Each measurement is the median across seeds 42, 43 and 44. Each seed uses six blocks of twelve graph replays per mode. Units are µs.

| Cold pattern | Fanout G=8 | Fanout G=64 | Direct G=64 | Full G=64 |
|---|---:|---:|---:|---:|
| Unique | 5348.35 | 871.81 | **823.68** | 1296.38 |
| Even | 5308.15 | 838.40 | **800.17** | 1200.55 |
| Concentrated | 4753.09 | **762.67** | 829.04 | 1172.14 |

The 6.23× improvement for concentrated reuse compares two group sizes under the same Fanout policy. At G=64, staging saves 8.0% over Direct on this distribution. Choose zero budget to avoid planner overhead when host rows are rarely shared. Results are specific to these shapes and GPU.

```sh
python -m benchmarks.replay --heads 64 --topk 2048 --group-heads 64 --seed 42 --rounds 6 --replays 12
```

## Original measurements

RTX 4060 Ti, WSL2, driver 621.40, PyTorch 2.10.0+cu128, CUDA toolkit 12.6. Synthetic B=16, H=8, K=1024, D=128. Each step selects 8,192 cold references. The two repeated workloads have the same number of distinct cold rows. Only the concentration of reuse changes.

| Cold pattern | Distinct | GPU only | Direct | First 128 | Fanout 128 | Full staging |
|---|---:|---:|---:|---:|---:|---:|
| All unique | 8,192 | 57.65 | **357.31** | 366.39 | 368.86 | 413.89 |
| 1,920 rows used twice | 6,272 | 52.12 | 352.56 | 356.78 | 351.30 | **312.51** |
| 128 rows used 16 times | 6,272 | 52.19 | 345.71 | 344.07 | **278.91** | 317.89 |

Latency in µs per graph replay. Bold marks the fastest host-backed path. All five modes use this repository's attention kernel. GPU only keeps the entire KV pool on device. Direct skips planning. First takes unique keys in atomic reservation order. Fanout ranks by reuse. Full reserves enough for all cold occurrences and stages each unique cold row once. These controls are local implementations.

In the concentrated case Fanout reduced latency by 19.3% versus Direct. Its 64 KiB staging payload used 1,184,788 bytes of total plan tensors, compared with 4 MiB of payload and 5,280,272 bytes total for Full. Uniformly spread reuse favored Full. With all unique rows, the planner added overhead.

**A limit worth investigating.** At H=64, K=2048 with the same 128 shared rows and budget, Fanout took 4,610.91 µs against Full at 1,297.33 µs in [one seed](../benchmarks/results/rtx4060ti-h64-k2048.json). Every unstaged occurrence can be read by eight head groups. Holding [K=1024 and increasing H to 64](../benchmarks/results/rtx4060ti-h64-k1024.json) also favored Full (629.33 vs 2,007.09 µs). Holding [H=8 and increasing K to 2048](../benchmarks/results/rtx4060ti-h8-k2048.json) favored Fanout (628.80 vs 708.33 µs). These single-seed controls motivate investigating cross-group reuse.

### Reproduce

The [benchmark](../benchmarks/replay.py) checks output and LSE against a separate FP32 PyTorch reference, then measures the captured path including plan resets, selection, gather, attention and reduction. Each seed reports the median of ten CUDA-event block averages of 40 graph replays, alternating policy order. The table takes the median of the three seed medians. Source revision `0d7f0cf`. Addresses and inputs repeat within a case. These are operator measurements on synthetic data. They do not establish service speedups or measured PCIe byte counts.

```sh
for seed in 42 43 44; do python -m benchmarks.replay --seed "$seed" > "seed-$seed.json"; done
python -m benchmarks.replay --budget 32
python -m benchmarks.replay --budget 512
python -m benchmarks.replay --heads 64 --topk 1024
python -m benchmarks.replay --heads 8 --topk 2048
python -m benchmarks.replay --heads 64 --topk 2048
for tool in memcheck racecheck synccheck; do
  compute-sanitizer --error-exitcode 44 --tool "$tool" python -m pytest -q tests || exit 1
done
```

For a local index trace use `python -m benchmarks.replay --trace ids.pt --batch B --topk K`. Supply a trusted `torch.save` int32 tensor of shape `[steps,B,K]`. Use -1 for padding, IDs 0–4095 for hot rows and 4096–135167 for cold rows. Preserve physical row sharing when remapping. The harness benchmarks each step separately with synthetic Q/K/V. Keep raw request traces private.
