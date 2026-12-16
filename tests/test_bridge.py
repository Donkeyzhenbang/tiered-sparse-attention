"""Exercise bridge lifecycle with CUDA tensors and a small native stand-in."""

from types import SimpleNamespace as Meta

import pytest
import torch

from tiered_attn.vllm_plugin import _install

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("mode", ["audit", "tiered"])
@pytest.mark.parametrize("split", [False, True])
def test_decode_bridge(mode, capsys, split):
    class Engine:
        dcp_world_size = 1
        scale = 0.06
        kv_cache_dtype = "auto"
        native_calls = 0

        def forward(self, layer, q, k_c_normed, k_pe, kv_cache, attn_metadata):
            slots = attn_metadata.slot_mapping
            kv_cache.view(-1, 576)[slots] = torch.cat([k_c_normed, k_pe], dim=-1)
            if attn_metadata.num_decodes:
                return self._forward_decode(q, kv_cache, attn_metadata, layer)

        def _forward_decode(self, q, kv, meta, layer):
            self.native_calls += 1
            sel = (
                kv[meta.decode.block_table[0].long()]
                .view(-1, 576)[: meta.max_seq_len]
                .float()
            )
            logits = torch.cat(q, dim=-1).float() @ sel.T * self.scale
            return (logits.softmax(-1) @ sel[:, :512]).bfloat16(), logits.logsumexp(-1)

    if split:

        def update(
            self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale
        ):
            kv_cache.view(-1, 576)[slot_mapping] = torch.cat(
                [kv_c_normed, k_pe], dim=-1
            )

        Engine.do_kv_cache_update = update
        Engine.forward_mqa = Engine._forward_decode
        del Engine._forward_decode
        del Engine.forward
    _install(Engine, mode, 2, 8)
    _install(Engine, mode, 2, 8)
    obj = Engine()
    kv = torch.zeros(6, 16, 576, dtype=torch.bfloat16, device="cuda")
    q = torch.randn(1, 16, 576, device="cuda", dtype=torch.bfloat16).split(
        [512, 64], -1
    )
    layer = Meta(layer_name="test.layer")

    def append(start, n, decode):
        slots = torch.arange(start, start + n, dtype=torch.int64, device="cuda")
        rows = torch.randn(n, 576, device="cuda", dtype=torch.bfloat16)
        length = start + n - 16
        dec = Meta(
            block_table=torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.int32),
            seq_lens=torch.tensor([length], device="cuda", dtype=torch.int32),
        )
        meta = Meta(
            num_actual_tokens=n,
            num_decodes=decode,
            num_decode_tokens=decode,
            max_seq_len=length,
            decode=dec,
            slot_mapping=slots,
        )
        if split:
            obj.do_kv_cache_update(
                rows[:, :512], rows[:, 512:], kv, slots, "auto", None
            )
            if decode:
                return obj.forward_mqa(q, kv, meta, layer)
            return None
        return obj.forward(layer, q, rows[:, :512], rows[:, 512:], kv, meta)

    append(16, 31, 0)
    for i in range(47, 52):
        got, lse = append(i, 1, 1)
        sel = kv.flatten(0, 1)[16 : i + 1].double()
        scores = torch.cat(q, -1).double() @ sel.T * obj.scale
        ref = scores.softmax(-1) @ sel[:, :512]
        torch.testing.assert_close(got.double(), ref, atol=0.005, rtol=0.005)
        torch.testing.assert_close(
            lse.double(), scores.logsumexp(-1), atol=1e-5, rtol=1e-5
        )
    assert obj._tsa_pages.plan.stats[1].item() == 20
    assert obj.native_calls == (5 if mode == "audit" else 0)
    assert ("TSA_AUDIT" if mode == "audit" else "TSA_ACTIVE") in capsys.readouterr().out
