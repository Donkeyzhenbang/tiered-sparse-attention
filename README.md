# GPU-Driven Tiered Attention Runtime

CUDA kernels for sparse attention over KV rows split between GPU memory and pinned host DRAM.

[Quick start](#quick-start) · [How it works](docs/runtime.md) · [DeepSeek benchmarks](docs/pro6000.md) · [中文设计说明](docs/idea.zh-CN.md)

## Why tiered attention?

Sparse attention tells us **which rows to read**. When the GPU cannot hold all of them, we still need to decide **which rows are worth copying**.

Reading a shared row from host memory for every query wastes PCIe bandwidth. Copying every distinct row to the GPU can exhaust the staging buffer. We count references on the GPU, stage the most reused rows once per step, and read the rest directly from host memory. Every selected position still participates in softmax.

## What changes in practice?

In a DeepSeek-V3.2 layer test, four queries referenced 2,826 distinct host rows. Only 2,048 fit in the staging buffer.

| Staging policy | Host references served from the buffer | Decode latency |
|---|---:|---:|
| First available rows | 5,730 / 7,832 | 855.91 µs |
| Most reused rows | 6,998 / 7,832 | **421.28 µs** |

Same kernel, same buffer, **2.03×** speedup. With little reuse, direct reads can be faster. [Setup and counterexamples](docs/pro6000.md) cover V3.2 and V4.1-Flash on RTX PRO 6000 using checkpoint weights and synthetic inputs. These timings cover one attention operation.

[DeepSeek-V4.1-Flash](docs/v41.md) shares selected KV rows across layers. Staging once per index group cuts 38 gathers to 8. At 32K with four queries on RTX 4060 Ti, sharing alone reduced 40 attention calls from **8.90 to 7.24 ms** with identical tiling and BF16 staging. This uses checkpoint weights and synthetic layer inputs.

## Quick start

From a checkout on Linux or WSL2, use CUDA-enabled PyTorch and an `nvcc` that supports your GPU.

```sh
python -m pip install -e '.[test]'
python -m pytest -q tests
python -m benchmarks.replay --seed 42
```

[Python API](docs/runtime.md) · [vLLM results](docs/serving.md#full-v2-lite-chat-serving-run-on-rtx-pro-6000) · [Raw results](benchmarks/results) · [MIT license](LICENSE)
