# DeepSeek validation

## Reproduce layer 0

```sh
python -m pip install -e '.[test,layer]'
python -m pytest tests -q
for n in 512 2048 8192; do
  python -m benchmarks.v2_layer --tokens "$n" || exit 1
done
```

The [V2-Lite-Chat script](../benchmarks/v2_layer.py) requests about 30 MB of byte ranges for the first layer's attention projections, normalization weights, BOS and a small embedding slice. It verifies SHA-256 and caches them locally. The [model and license](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/tree/85864749cd611b4353ce1decdb286193298f64c7) are separate from this repository. The fixture uses repeated arithmetic text, BOS and four causal query positions. YaRN and the attention scale follow the [pinned reference](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/85864749cd611b4353ce1decdb286193298f64c7/modeling_deepseek.py).

The [local results](../benchmarks/results/v2) compare four budgets against two calculations. The absorbed FP32 reference checks the CUDA operation. Separately, expanded BF16 K/V projections and the final output projection measure differences introduced by reordering and rounding. Across the three lengths the largest latent absolute error was below 8e-6. Minimum projected cosine was above 0.99999. These measurements cover layer 0 only. V2-Lite uses dense MLA. Every visible position is included.

## Reproduce V3.2 sparse selections

```sh
for n in 4096 8192 16384; do
  python -m benchmarks.v32_layer --tokens "$n" || exit 1
done
```

The [sparse fixture](../benchmarks/v32_layer.py) reads roughly 200 MiB from the [pinned DeepSeek-V3.2 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6). Only the first 512 embedding rows and layer 0 attention, normalization and indexer weights are needed. Cache files stay local. Synthetic token IDs exercise four consecutive causal query positions at the end of each sequence.

The PyTorch implementation follows the [published model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py). It computes the 64-head indexer with split-half rotary features, normalized Hadamard rotation, E4M3 round trips and weighted ReLU scores. It selects 2,048 unique causal positions per query. Projections use dequantized FP32 arithmetic, so individual index decisions near ties can differ from the original FP8 kernels. No independent parity claim is made for the indexer. The 128-head MLA uses interleaved rotary features. The first 512 context positions are hot. Selected IDs are checked against dense on-device FP32 recomputation with the same selections masked in. The output projection is also compared.

[RTX 4060 Ti results](../benchmarks/results/v32) in µs for the attention operator only. Each column is a median of ten 20-replay graph blocks with alternating order. Inputs repeat within a case. Indexer, projection, prompt processing and server overhead are excluded.

| Context | GPU only | Direct | First 128 | Fanout 128 | Fanout 512 | Full |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 802.00 | 1756.59 | 1794.89 | 1801.78 | 1595.26 | 932.33 |
| 8192 | 801.63 | 1787.00 | 1764.02 | 1774.68 | 1638.04 | 961.25 |
| 16384 | 802.43 | 1810.08 | 1777.30 | 1793.71 | 1687.08 | 959.33 |

Across these cases the maximum absolute latent error was below 7e-8. Maximum absolute error is specific to this layer and input magnitude. The 128-row policy offered no consistent win over direct reads. A 512-row budget helped modestly, while full deduplicated staging won among host-backed modes. Four groups of 32 heads still issue repeated logical reads for unstaged positions. These controls use the same local kernel throughout. They do not measure the full 685B model.

## Experimental serving integration

Use the optional plugin with a single local, eager vLLM worker, BF16 KV, one-token decode and no speculation or DCP. It instruments private TRITON_MLA methods. The [0.13.0](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/v1/attention/backends/mla/triton_mla.py) path refreshes writes on attention forward. On 0.32.0 the worker updates the mirror in `do_kv_cache_update` and consumes it in `forward_mqa`. Both versions leave native prefill enabled.

The engine retains the GPU cache. Every other physical page is mirrored into pinned memory as slots are written, even if a page has been reused. Decode routes those positions through mapped host reads or staging. With shared prefixes, multiple requests can reference the same physical page. This design allows same-input validation. It adds storage, so memory savings require a different allocator integration.

### Single GPU procedure

Use a fresh environment with the CUDA toolkit, vLLM 0.32.0 and the local V2-Lite-Chat snapshot above. Install the plugin using the engine's PyTorch. Keep the server on loopback. Run from the repository root.

```sh
python -m pip install --no-deps -e .
export NO_PROXY=localhost,127.0.0.1
python -m benchmarks.service_matrix --model /path/to/DeepSeek-V2-Lite-Chat --moe-backend triton --output service-results
python -m benchmarks.service_report --model /path/to/DeepSeek-V2-Lite-Chat --directory service-results
```

The [driver](../benchmarks/service_matrix.py) starts and stops five independent HTTP servers in sequence. Defaults include prefix caching, 2,048 pages of 16 tokens, length 4,096, at most eight concurrent sequences and 128 staging rows. Existing logs are protected against overwrite. To rerun a subset, choose a fresh directory and pass e.g. `--runs audit tiered-1`.

1. **audit** computes both paths on identical inputs, checks BF16 latent outputs with absolute and relative tolerances of 0.015625, and returns native outputs. Audit timings include synchronization. [Log verification](../benchmarks/check_service.py) checks every layer and step, requires cold reads and staging, and rejects invalid mappings.
2. **off** runs native decode. **tiered** returns the candidate latent output for generation. Each runs twice in opposite order. Worker activation markers are required for all 27 layers.
3. The [streaming probe](../benchmarks/serve_probe.py) warms up before timing, checks complete SSE responses, and records prompt hashes, generated token IDs, TTFT, per-request time per output token, latency and aggregate output tokens/s. Each concurrency uses distinct measured prompts. Responses are forced to 32 tokens regardless of EOS to match work. The [separate quality probe](../benchmarks/quality_probe.py) permits EOS, checks exact numeric answers to eight retrieval and eight addition questions, and records the gap between the top two log probabilities. These are smoke checks only.
4. Inspect `summary.json` for cross-run and within-mode greedy token differences. After a first different token, the two prompts no longer share the same generated prefix. Use audit comparisons or matched-prefix replay to isolate decoder error. Output differences are reported independently of timing.

Outside the driver the plugin is off unless `TSA_VLLM_MODE` is explicitly set to `audit` or `tiered`. Restart without this variable for native execution. Graph tests cover the standalone operator. This service adapter requires eager execution.

## Full V2-Lite-Chat serving run on RTX PRO 6000

[Verified checkpoint](../benchmarks/results/pro6000/checkpoint.json) · [Worker and client report](../benchmarks/results/pro6000/service.json)

The vLLM 0.32.0 HTTP service loaded all four BF16 shards (27 layers). PyTorch 2.13.0+cu130 on one RTX PRO 6000 Blackwell Server Edition. FlashInfer's default fused MoE compilation initially failed with exit 137. All five measured servers used Triton experts and TRITON_MLA with the same engine settings. After audit shutdown a port bind hit TIME_WAIT. The driver now reuses released sockets. The four timing runs used a fresh loopback port.

**Audit.** All 27 layers contributed to each of 103 decode steps, including batches up to eight. Across 2,781 same-input comparisons the maximum absolute difference was 0.125. The largest mean absolute difference in any record was 0.000397 or less. All records passed the preconfigured mixed absolute and relative tolerance. There were zero invalid mappings. Of 2,347,002 cold references, 380,160 used staging and 1,966,842 used direct host reads. Both candidate servers reported all 27 active layers.

**Timing.** Each run measured 24 requests at each of five workload and concurrency settings. There were 120 timed requests per run, 480 across both pairs. Each request generated 32 tokens with EOS ignored. These are local client measurements with native prefix caching enabled. The test is limited to short, synthetic retrieval requests. It measures actual model execution, including the cost of refreshing the mirror.

Mean of the two run medians, ms per generated token after the first. Positive differences mean slower generation.

| Workload | Concurrency | Native | Tiered | Change |
|---|---:|---:|---:|---:|
| Mixed length | 1 | 26.12 | 27.59 | +5.6% |
| Mixed length | 4 | 27.73 | 29.14 | +5.1% |
| Mixed length | 8 | 28.89 | 30.50 | +5.6% |
| Shared prefix | 4 | 27.74 | 29.37 | +5.9% |
| Shared prefix | 8 | 28.07 | 29.30 | +4.4% |

The dense V2-Lite mirror path was slower across all five workloads. The bridge touches host memory even when the whole model and cache fit on the GPU. These results support testing an allocator with a binding memory budget. They provide no evidence for a dense serving speedup or net VRAM savings.

**Output checks.** The fixed-length probe deliberately ignores EOS. The two paired comparisons differed on 71/120 and 69/120 raw token sequences. Of those, 69 and 67 first differed after EOS (ID 100001). Before EOS, each pair matched on 118/120 responses. Requests 160 (mixed, concurrency 8) and 105 (shared, concurrency 4) alternated between a bare number and a sentence giving the same number. Both first differed at the initial prefill token. Those same two prompts also varied between the two native runs and between the two tiered runs. All four runs gave the requested code on 119/120 prompts. All returned the document number 103 in place of code 2403 on one prompt.

**Separate labeled probe.** All four runs produced identical token sequences across the 16 examples with normal EOS. Only 3/16 followed the exact number-only format. After examining this failure we added a secondary numeric diagnostic for a single code sentence or addition equation. It counted 16/16 correct numeric answers. Both scores are reported. These synthetic prompts do not establish general model quality.

The two auxiliary reporting tests were added after the GPU run. The engine runs used the same worker code throughout. The full CUDA test pass and each of memcheck, racecheck and synccheck covered 85 tests with zero reported errors or hazards. The final local suite passed 87 tests.
