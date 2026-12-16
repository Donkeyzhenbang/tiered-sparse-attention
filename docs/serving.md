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

## Experimental serving integration

The optional plugin instruments the [vLLM 0.13.0 Triton MLA backend](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/v1/attention/backends/mla/triton_mla.py) inside the worker process. It is dormant by default. This interface is private and version specific. Use an isolated validation environment, one GPU, local loopback, unquantized BF16 KV, eager execution and single-token decode. Keep speculation, DCP, remote transfers, prefix caching and worker restarts disabled for the initial experiment.

The engine retains its GPU cache for prefill. Every Nth physical page is mirrored into pinned memory as slots are populated. Decode routes those positions through mapped host reads or staging. Calls sharing a batch use the same physical page mapping. This makes it possible to check native outputs on identical inputs. Reporting memory savings requires replacing the original allocation in a subsequent integration. A mirror increases total storage.

Install a CUDA toolkit supporting the GPU and a compatible vLLM wheel in a fresh environment. Install this package without changing the engine's PyTorch version. Set MODEL to the local directory of the exact V2-Lite-Chat snapshot above. Record version, GPU, checkpoint revision and launch arguments with results.

```sh
python -m pip install 'vllm==0.13.0'
python -m pip install --no-deps -e .
mkdir -p service-results
export MODEL=/path/to/DeepSeek-V2-Lite-Chat
export TSA_VLLM_MODE=off
vllm serve "$MODEL" --host 127.0.0.1 --port 8106 --served-model-name v2-lite \
  --dtype bfloat16 --kv-cache-dtype auto --attention-backend TRITON_MLA \
  --enforce-eager --max-model-len 4096 --max-num-seqs 8 --block-size 16 \
  --no-enable-prefix-caching --num-gpu-blocks-override 2048 \
  2>&1 | tee "service-results/$TSA_VLLM_MODE.log"
```

Run the probe in a second shell after startup. Restart only this test server with each successive mode.

1. **off** runs native decode. Save the baseline.

   ```sh
   python -m benchmarks.serve_probe --output service-results/off.json
   ```

2. **audit** runs both decoders on each step, checks for invalid mappings and compares latent outputs. It returns native outputs. Require TSA_AUDIT lines for every layer, nonzero cold reads and zero invalid positions. Ignore audit timings.

   ```sh
   python -m benchmarks.serve_probe --requests 4 --tokens 8 --output service-results/audit.json
   ```

3. **tiered** returns the candidate latent values for real generation. Require TSA_ACTIVE markers for all 27 layers. Missing markers invalidate the run, even if the server responds successfully.

   ```sh
   python -m benchmarks.serve_probe --output service-results/tiered.json --reference service-results/off.json
   ```

The probe checks prompt token hashes and greedy token IDs, recording the first divergence. It measures client TTFT, mean post-first-token interval per request, latency and aggregate generated tokens per second for fixed-length responses. Include warmups outside timing. Alternate native and candidate order across repetitions and inspect tail variation. Run a separate labeled quality evaluation before making deployment claims. A token mismatch needs a fixed-prefix replay and logit investigation. Restart without TSA_VLLM_MODE to restore native execution.

Local tests exercise the page mapping, overwrite, graph replay, mirror-only reads, a stub engine and an SSE fixture. The commands above are an integration protocol. Only captured worker logs, model generations and service measurements can establish the end-to-end result.
