"""Opt-in single-GPU vLLM 0.13.0 / 0.32.0 validation bridge for TRITON_MLA.

Set TSA_VLLM_MODE=audit or tiered before launching an eager worker. Native
prefill and original GPU storage stay live. No vLLM files are modified.
"""

import functools
from importlib.metadata import version
import json
import os


def register():
    mode = os.getenv("TSA_VLLM_MODE", "off")
    if mode == "off":
        return
    if mode not in ("audit", "tiered") or version("vllm").split("+")[0] not in {
        "0.13.0",
        "0.32.0",
    }:
        raise RuntimeError(
            "use vLLM 0.13.0 or 0.32.0 and TSA_VLLM_MODE=audit or tiered"
        )
    from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

    _install(
        TritonMLAImpl,
        mode,
        int(os.getenv("TSA_PERIOD", "2")),
        int(os.getenv("TSA_BUDGET", "128")),
    )


def _install(cls, mode, period, budget):
    import torch
    from .pages import PageMirror

    config = (mode, period, budget)
    if getattr(cls, "_tsa_config", None) == config:
        return
    if hasattr(cls, "_tsa_config") or period < 1 or budget < 0:
        raise ValueError("invalid or conflicting page bridge configuration")
    split = hasattr(cls, "forward_mqa") and hasattr(cls, "do_kv_cache_update")
    if split:
        native_update = cls.do_kv_cache_update
        native_decode = cls.forward_mqa
    else:
        native_forward = cls.forward
        native_decode = cls._forward_decode

    def ensure_pool(self, kv):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("use --enforce-eager for this integration")
        if not hasattr(self, "_tsa_pages"):
            self._tsa_pages = PageMirror(kv, period=period)
            self._tsa_count = 0
        pool = self._tsa_pages
        if pool.gpu.data_ptr() != kv.data_ptr() or kv.shape != (
            pool.rows // pool.page,
            pool.page,
            576,
        ):
            raise RuntimeError("KV storage changed. Restart the validation worker.")
        return pool

    def refresh(self, kv, meta):
        pool = ensure_pool(self, kv)
        if meta.slot_mapping.numel() < meta.num_actual_tokens:
            raise RuntimeError("short slot mapping")
        pool.refresh(meta.slot_mapping.flatten()[: meta.num_actual_tokens])
        return pool

    if split:

        @functools.wraps(native_update)
        def update(
            self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
        ):
            result = native_update(
                self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
            )
            if kv_cache.numel() and slot_mapping is not None:
                pool = ensure_pool(self, kv_cache)
                pool.refresh(slot_mapping.flatten())
            return result
    else:

        @functools.wraps(native_forward)
        def forward(
            self, layer, q, k_c_normed, k_pe, kv_cache, attn_metadata, *args, **kwargs
        ):
            result = native_forward(
                self,
                layer,
                q,
                k_c_normed,
                k_pe,
                kv_cache,
                attn_metadata,
                *args,
                **kwargs,
            )
            # Mixed batches refresh once in decode, after native cache append.
            if (
                attn_metadata is not None
                and not attn_metadata.num_decodes
                and kv_cache.numel()
            ):
                refresh(self, kv_cache, attn_metadata)
            return result

    @functools.wraps(native_decode)
    def decode(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        meta = attn_metadata
        kv = kv_c_and_k_pe_cache
        if (
            self.dcp_world_size != 1
            or meta.num_decode_tokens != meta.num_decodes
            or meta.decode is None
            or self.kv_cache_dtype.startswith("fp8")
        ):
            raise RuntimeError("requires single-token BF16 decode without DCP")
        pool = ensure_pool(self, kv) if split else refresh(self, kv, meta)
        query = torch.cat(q, dim=-1) if isinstance(q, tuple) else q.contiguous()
        b = len(query)
        if b != meta.num_decodes:
            raise RuntimeError("mismatched decode batch")
        # Round up to keep one reusable workspace across adjacent lengths.
        capacity = 1 << (max(int(meta.max_seq_len), 128) - 1).bit_length()
        out, lse = pool.decode(
            query,
            meta.decode.block_table[:b],
            meta.decode.seq_lens[:b],
            capacity=capacity,
            scale=self.scale,
            budget=budget,
        )
        candidate = out.to(query.dtype)
        self._tsa_count += 1
        if mode == "audit":
            native = native_decode(self, q, kv, meta, layer)
            stats = pool.plan.stats.tolist()
            if stats[3]:
                raise RuntimeError(f"unmapped or invalid positions: {stats[3]}")
            err = (candidate.float() - native[0].float()).abs()
            torch.testing.assert_close(
                candidate, native[0], atol=0.015625, rtol=0.015625
            )
            print(
                "TSA_AUDIT "
                + json.dumps(
                    dict(
                        layer=getattr(layer, "layer_name", "unknown"),
                        step=self._tsa_count,
                        batch=b,
                        capacity=capacity,
                        stats=stats,
                        max_abs=err.max().item(),
                        mean_abs=err.mean().item(),
                    )
                ),
                flush=True,
            )
            return native
        if self._tsa_count == 1:
            print(
                "TSA_ACTIVE " + str(getattr(layer, "layer_name", "unknown")), flush=True
            )
        return candidate, lse

    if split:
        cls.do_kv_cache_update = update
        cls.forward_mqa = decode
    else:
        cls.forward = forward
        cls._forward_decode = decode
    cls._tsa_config = config
