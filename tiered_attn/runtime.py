"""Fixed-shape GPU planner and BF16 sparse multi-query attention."""

from contextlib import contextmanager
import ctypes as ct
import functools
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch


@functools.lru_cache
def _library(arch):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("Put a matching CUDA toolkit's nvcc on PATH")
    src = Path(__file__).with_name("kernels.cu")
    version = subprocess.check_output([nvcc, "--version"])
    key = hashlib.sha256(
        src.read_bytes()
        + src.with_name("mla.cuh").read_bytes()
        + src.with_name("pages.cuh").read_bytes()
        + version
        + arch.encode()
    ).hexdigest()[:20]
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "tiered_attn"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    so = cache / f"{key}.so"
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            target = Path(tmp) / "kernels.so"
            subprocess.run(
                [
                    nvcc,
                    "-std=c++17",
                    "-O3",
                    "-lineinfo",
                    "-shared",
                    "-Xcompiler=-fPIC",
                    f"-arch=sm_{arch}",
                    str(src),
                    "-o",
                    str(target),
                ],
                check=True,
            )
            os.replace(target, so)
    lib = ct.CDLL(str(so))
    ptr, num = ct.c_void_p, ct.c_int
    lib.mapped.argtypes = [ptr, ct.POINTER(ptr)]
    lib.plan.argtypes = [ptr] * 11 + [num] * 8
    lib.attention.argtypes = [ptr] * 10 + [num] * 8
    lib.mla.argtypes = [ptr] * 10 + [num] * 8 + [ct.c_float, ptr, num, num]
    lib.refresh.argtypes = [ptr] * 4 + [num] * 4 + [ptr]
    lib.map_pages.argtypes = [ptr] * 5 + [num] * 7
    return lib


def _check(status):
    if status:
        raise RuntimeError(f"CUDA runtime error {status}")


def _validate(x, shape, device, dtype):
    if (
        x.device != device
        or x.dtype != dtype
        or tuple(x.shape) != shape
        or x.layout != torch.strided
        or not x.is_contiguous()
        or x.requires_grad
        or x.is_neg()
        or x.data_ptr() % 16
    ):
        raise ValueError(
            f"expected contiguous aligned {dtype} {shape} on {device}, no grad"
        )


class TieredAttention:
    """A single-stream plan. Output, LSE and diagnostics are overwritten on each run.

    IDs address hot rows first, then cold. -1 means padding. Other invalid IDs
    are masked and counted. Inputs must not alias plan buffers. Do not resize
    the pools, or mutate host memory while any GPU work may still read it.
    """

    sink = None
    cold_shape = None
    expand = False
    split_rows = 128
    _sharing = False

    def _layout(self, hot, cold):
        if (
            hot.ndim != 3
            or cold.ndim != 3
            or not hot.is_cuda
            or hot.size(2) not in (64, 128)
        ):
            raise ValueError("expected CUDA hot and CPU cold [rows,2,D], D=64 or 128")
        self.qdim = d = hot.size(2)
        self.scale = None
        return d, (2, d), torch.bfloat16

    def __init__(
        self,
        hot,
        cold,
        batch,
        heads,
        topk,
        budget,
        policy="fanout",
        *,
        group_heads=None,
    ):
        if group_heads is None and type(heads) is int:
            group_heads = (
                min(64, max(8, 1 << (heads - 1).bit_length()))
                if 1 <= heads <= 65535
                else 8
            )
        if type(group_heads) is not int or group_heads not in (8, 16, 32, 64):
            raise ValueError("group_heads must be 8, 16, 32 or 64")
        self.group_heads = group_heads
        d, row, dtype = self._layout(hot, cold)
        cold_row = self.cold_shape or row
        self.width = math.prod(cold_row) * hot.element_size() // 2
        if len(hot) + len(cold) >= 2**31 - 1:
            raise ValueError("total row count must fit int32")
        _validate(hot, (len(hot), *row), hot.device, dtype)
        _validate(cold, (len(cold), *cold_row), torch.device("cpu"), dtype)
        if len(cold) and not cold.is_pinned():
            raise ValueError("cold pool must be pinned")
        if any(type(x) is not int for x in (batch, heads, topk, budget)):
            raise ValueError("dimensions and budget must be integers")
        if not (
            0 < batch <= 65535
            and 0 < heads <= 65535
            and 0 < topk
            and batch * topk <= 2**25
            and batch * heads < 2**31
        ):
            raise ValueError("invalid batch, heads or topk")
        n = batch * topk
        if not 0 <= budget <= min(n, len(cold)):
            raise ValueError(
                "budget must be between 0 and min(batch * topk, cold rows)"
            )
        if policy not in ("fanout", "first", "direct") or (
            policy == "direct" and budget
        ):
            raise ValueError("use fanout, first or direct (budget 0)")
        if hot.device.index != torch.cuda.current_device():
            raise ValueError("set the current CUDA device to the hot pool device")
        self.device = hot.device
        self.hot, self.cold = hot, cold
        self.batch, self.heads, self.topk, self.d = batch, heads, topk, d
        self.budget = budget
        self.policy = policy if budget else "direct"
        self.lib = _library("%d%d" % torch.cuda.get_device_capability())
        self.host = ct.c_void_p()
        if len(cold):
            _check(self.lib.mapped(cold.data_ptr(), ct.byref(self.host)))

        def alloc(*shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.table = 1 << (2 * n - 1).bit_length()
        self.stage = (
            alloc(budget, 512, dtype=torch.bfloat16)
            if self.expand
            else alloc(budget, *cold_row, dtype=dtype)
        )
        self.admitted = alloc(budget)
        self.stats = alloc(4)
        self.parts = alloc(
            batch,
            heads,
            (topk + self.split_rows - 1) // self.split_rows,
            d + 1,
            dtype=torch.float32,
        )
        self.out = alloc(batch, heads, d, dtype=torch.float32)
        self.lse = alloc(batch, heads, dtype=torch.float32)
        if budget:
            self.keys = alloc(self.table)
            self.counts = alloc(self.table)
            self.slots = alloc(self.table)
            self.tags = alloc(batch, topk)
            if self.policy == "fanout":
                self.hist = alloc(n + 1)

        self._initial_state = self._storage()

    def _storage(self):
        # Never launch with a resized tensor or a modified capacity. In a
        # captured graph callers must keep the same storage alive on replay.
        config = (
            self.batch,
            self.heads,
            self.topk,
            self.d,
            self.table,
            self.group_heads,
            self.qdim,
            self.split_rows,
            self.expand,
            self.scale,
            self.width,
            self.budget,
            self.policy,
            self.device,
            self.host.value,
        )
        tensors = tuple(x for x in vars(self).values() if isinstance(x, torch.Tensor))
        return config, tuple(
            (p.data_ptr(), p.shape, p.stride(), p.dtype, p.device) for p in tensors
        )

    @property
    def workspace_bytes(self):
        """Persistent plan tensors including outputs, excluding pools and torch scratch."""
        return sum(
            t.nbytes
            for t in vars(self).values()
            if isinstance(t, torch.Tensor)
            and t is not self.hot
            and t is not self.cold
            and t is not self.sink
        )

    def _route(self, ids, s, stage):
        b, k = self.batch, self.topk
        hot, cold = len(self.hot), len(self.cold)
        self.stats.zero_()
        route = ids
        if self.budget:
            self.keys.fill_(-1)
            self.counts.zero_()
            self.slots.fill_(-1)
            self.admitted.fill_(-1)
            hist = self.hist.zero_().data_ptr() if self.policy == "fanout" else None
            _check(
                self.lib.plan(
                    s,
                    ids.data_ptr(),
                    self.keys.data_ptr(),
                    self.counts.data_ptr(),
                    self.tags.data_ptr(),
                    self.slots.data_ptr(),
                    self.admitted.data_ptr(),
                    self.stats.data_ptr(),
                    hist,
                    self.host,
                    stage.data_ptr(),
                    b * k,
                    hot,
                    cold,
                    self.table,
                    self.budget,
                    self.width,
                    2 if self.heads <= self.group_heads and not self._sharing else 1,
                    self.expand,
                )
            )
            route = self.tags
        return route

    def _check_storage(self):
        if (
            self.device.index != torch.cuda.current_device()
            or self._storage() != self._initial_state
        ):
            raise ValueError("device, config or storage changed since plan creation")

    def __call__(self, q, ids):
        if self._sharing:
            raise RuntimeError("use the active shared route")
        self._check_storage()
        _validate(q, (self.batch, self.heads, self.qdim), self.device, torch.bfloat16)
        _validate(ids, (self.batch, self.topk), self.device, torch.int32)
        s = torch.cuda.current_stream().cuda_stream
        route = self._route(ids, s, self.stage)
        return self._launch(q, route, self.hot, self.sink, s)

    def _launch(self, q, route, window, sink, s):
        b, h, k, d = self.batch, self.heads, self.topk, self.d
        hot, cold = len(self.hot), len(self.cold)
        args = (
            s,
            q.data_ptr(),
            window.data_ptr(),
            self.host,
            self.stage.data_ptr(),
            route.data_ptr(),
            self.parts.data_ptr(),
            self.out.data_ptr(),
            self.lse.data_ptr(),
            self.stats.data_ptr(),
            b,
            h,
            k,
            hot,
            cold,
        )
        if self.scale is None:
            _check(self.lib.attention(*args, d, not self.budget, self.group_heads))
        else:
            _check(
                self.lib.mla(
                    *args,
                    self.width,
                    not self.budget,
                    self.group_heads,
                    self.scale,
                    sink.data_ptr() if sink is not None else None,
                    self.split_rows,
                    self.expand,
                )
            )
        return self.out, self.lse


class TieredMLA(TieredAttention):
    """Decode using absorbed Q and post-RoPE compressed DeepSeek KV rows.

    Pass the layer's effective softmax scale, including any YaRN correction.
    Returns FP32 latent output before W_UV, and natural-log LSE.
    """

    def __init__(
        self,
        hot,
        cold,
        batch,
        heads,
        topk,
        budget,
        *,
        scale,
        policy="fanout",
        group_heads=None,
    ):
        if (
            not isinstance(scale, (int, float))
            or isinstance(scale, bool)
            or not math.isfinite(scale)
            or scale <= 0
            or not 0 < ct.c_float(scale).value < math.inf
        ):
            raise ValueError("scale must be a finite positive FP32 scalar")
        self.scale = float(scale)
        if group_heads is None and type(heads) is int and heads > 32:
            group_heads = 32
        super().__init__(
            hot, cold, batch, heads, topk, budget, policy, group_heads=group_heads
        )

    def _layout(self, hot, cold):
        if hot.ndim != 2 or cold.ndim != 2 or not hot.is_cuda or self.group_heads > 32:
            raise ValueError("expected 2D MLA pools with CUDA hot and group_heads <=32")
        self.qdim = 576
        if hot.dtype == torch.bfloat16:
            return 512, (576,), torch.bfloat16
        if hot.dtype == torch.uint8:
            return 512, (656,), torch.uint8
        raise ValueError("expected BF16 latent rows or uint8 DSV3.2 rows")


class TieredV41(TieredMLA):
    """Mixed V4.1 window and compressed pool. Returns output and sink-inclusive ln LSE.

    Supply a finite FP32 natural-log sink per head and BF16 post-RoPE queries.
    The caller applies inverse RoPE and the grouped output projection.
    """

    cold_shape = (288,)

    def __init__(
        self,
        window,
        compressed,
        batch,
        heads,
        topk,
        budget,
        *,
        sink,
        policy="fanout",
        group_heads=None,
        split_rows=128,
        expand=False,
    ):
        if type(split_rows) is not int or split_rows not in (16, 32, 64, 128):
            raise ValueError("split_rows must be 16, 32, 64 or 128")
        if type(expand) is not bool:
            raise ValueError("expand must be a bool")
        self.expand = expand
        self.split_rows = split_rows
        _validate(sink, (heads,), window.device, torch.float32)
        self.sink = sink
        super().__init__(
            window,
            compressed,
            batch,
            heads,
            topk,
            budget,
            scale=512**-0.5,
            policy=policy,
            group_heads=group_heads,
        )

    def _layout(self, hot, cold):
        if hot.ndim != 2 or cold.ndim != 2 or not hot.is_cuda or self.group_heads > 32:
            raise ValueError(
                "expected 2D V4.1 pools with CUDA window and group_heads <=32"
            )
        self.qdim = 512
        return 512, (528,), torch.uint8

    @contextmanager
    def share(self, ids):
        """Stage once for layers sharing the exact same compressed KV and indices.

        Window contents, Q and sink are layer-specific. Window row numbering
        must stay fixed. Consume or copy the returned buffers before the next
        layer. Open a fresh scope at each source change and decode step.
        """
        if self._sharing:
            raise RuntimeError("nested sharing would overwrite the current route")
        self._check_storage()
        _validate(ids, (self.batch, self.topk), self.device, torch.int32)
        stream = torch.cuda.current_stream().cuda_stream
        self._sharing = True
        try:
            route = self._route(ids, stream, self.stage)
        except BaseException:
            self._sharing = False
            raise
        active = True

        def apply(q, window, sink):
            if not active or torch.cuda.current_stream().cuda_stream != stream:
                raise RuntimeError("expired route or different stream")
            self._check_storage()
            _validate(q, (self.batch, self.heads, 512), self.device, torch.bfloat16)
            _validate(route, (self.batch, self.topk), self.device, torch.int32)
            _validate(window, self.hot.shape, self.device, torch.uint8)
            _validate(sink, (self.heads,), self.device, torch.float32)
            return self._launch(q, route, window, sink, stream)

        try:
            yield apply
        finally:
            active = False
            self._sharing = False
