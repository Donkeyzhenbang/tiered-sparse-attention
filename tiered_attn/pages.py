"""BF16 paged decode bridge. Retains device pages for native prefill and A/B."""

import ctypes as ct

import torch

from .runtime import TieredMLA, _check, _library, _validate


class PageMirror:
    """Mirror every Nth GPU page to mapped CPU RAM. All calls share one stream.

    Inputs use engine-allocated physical slots. Refresh every live write, including
    prefill and reused pages. Never change backing storage during the lifetime of
    this mirror. Building and warming plans must precede CUDA graph capture.
    """

    def __init__(self, pages, *, period=2):
        if (
            pages.ndim != 3
            or not pages.is_cuda
            or pages.size(2) != 576
            or pages.device.index != torch.cuda.current_device()
            or not pages.size(1)
            or type(period) is not int
            or not 1 <= period <= len(pages)
        ):
            raise ValueError("expected [blocks,page_size,576] and a valid page period")
        _validate(pages, tuple(pages.shape), pages.device, torch.bfloat16)
        self.gpu = pages.view(-1, 576)
        self.page = pages.size(1)
        self.period = period
        self.rows = len(self.gpu)
        n = len(pages) // period * self.page
        if n + self.rows >= 2**31 - 1:
            raise ValueError("total row count must fit int32")
        self.host = torch.empty(n, 576, dtype=torch.bfloat16, pin_memory=True)
        self.valid = torch.zeros(n, dtype=torch.int32, device=pages.device)
        self.lib = _library("%d%d" % torch.cuda.get_device_capability())
        self.mapped = ct.c_void_p()
        _check(self.lib.mapped(self.host.data_ptr(), ct.byref(self.mapped)))
        self._initial = self._storage()
        self.plan = None

    def _storage(self):
        return (
            self.page,
            self.period,
            self.rows,
            self.mapped.value,
            *(
                (x.data_ptr(), x.shape, x.stride(), x.dtype, x.device)
                for x in (self.gpu, self.host, self.valid)
            ),
        )

    def _stream(self):
        if (
            self._storage() != self._initial
            or self.gpu.device.index != torch.cuda.current_device()
        ):
            raise ValueError("page storage or device changed")
        return torch.cuda.current_stream().cuda_stream

    def refresh(self, slots):
        if slots.ndim != 1 or slots.numel() > 2**25:
            raise ValueError("expected flat slot mapping")
        _validate(slots, (len(slots),), self.gpu.device, torch.int64)
        _check(
            self.lib.refresh(
                self._stream(),
                self.gpu.data_ptr(),
                self.mapped,
                slots.data_ptr(),
                len(slots),
                self.rows,
                self.page,
                self.period,
                self.valid.data_ptr(),
            )
        )

    def decode(self, q, table, lengths, *, capacity, scale, budget):
        b, h, d = q.shape
        if (
            d != 576
            or table.ndim != 2
            or table.shape[0] != b
            or table.stride(1) != 1
            or not 0 < table.stride(0) < 2**31
            or not 0 < table.shape[1] <= table.stride(0)
            or table.dtype != torch.int32
            or table.device != self.gpu.device
            or table.is_neg()
        ):
            raise ValueError("invalid query or paged block table")
        _validate(lengths, (b,), self.gpu.device, torch.int32)
        if (
            type(budget) is not int
            or budget < 0
            or type(capacity) is not int
            or capacity <= 0
        ):
            raise ValueError("invalid capacity or budget")
        stream = self._stream()
        key = (b, h, capacity, scale, budget)
        if self.plan is None or self.key != key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm the exact page plan before capture")
            self.plan = TieredMLA(
                self.gpu,
                self.host,
                b,
                h,
                capacity,
                min(budget, len(self.host), b * capacity),
                scale=scale,
            )
            self.key = key
            self._ids = torch.empty(
                b, capacity, dtype=torch.int32, device=self.gpu.device
            )
        _validate(self._ids, (b, capacity), self.gpu.device, torch.int32)
        _check(
            self.lib.map_pages(
                stream,
                table.data_ptr(),
                lengths.data_ptr(),
                self.valid.data_ptr(),
                self._ids.data_ptr(),
                b * capacity,
                capacity,
                table.stride(0),
                table.size(1),
                self.rows,
                self.page,
                self.period,
            )
        )
        return self.plan(q, self._ids)
