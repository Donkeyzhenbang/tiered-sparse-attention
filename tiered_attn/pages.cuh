// SPDX-License-Identifier: MIT
#pragma once

// Mirror selected pages into pinned DRAM after the serving engine writes KV.
// One writer per live slot. The engine keeps its original cache for prefill
// and for the optional shadow comparison against its native decode.
__global__ void refresh_pages(const BF* gpu, BF* host, const int64_t* slots,
                              int n, int rows, int page, int period, int* valid) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= n) return;
  int64_t slot = slots[i];
  if (slot < 0 || slot >= rows) return;
  int block = int(slot) / page;
  if (block % period != period - 1) return;
  int dst = (block / period) * page + int(slot) % page;
  int lane = threadIdx.x % 32;
  for (int j = lane; j < 72; j += 32) {
    reinterpret_cast<int4*>(host)[size_t(dst) * 72 + j] =
        reinterpret_cast<const int4*>(gpu)[size_t(slot) * 72 + j];
  }
  if (lane == 0) valid[dst] = 1;
}

extern "C" int refresh(Stream s, const BF* gpu, BF* host, const int64_t* slots,
                       int n, int rows, int page, int period, int* valid) {
  if (n) refresh_pages<<<blocks(n * 32), kThreads, 0, s>>>(
      gpu, host, slots, n, rows, page, period, valid);
  return int(cudaGetLastError());
}

// Produce fixed-capacity physical IDs entirely on the GPU. Reads of invalid
// pages or unseen host slots are masked and reported by the attention plan.
__global__ void page_ids(const int* table, const int* lengths, const int* valid,
                         int* ids, int n, int K, int stride, int cols, int rows,
                         int page, int period) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int b = i / K, pos = i % K;
  int len = lengths[b];
  int col = pos / page;
  if (len < 0 || len > K) { ids[i] = -2; return; }
  if (pos >= len) { ids[i] = -1; return; }
  if (col >= cols) { ids[i] = -2; return; }
  int block = table[size_t(b) * stride + col];
  if (block < 0 || block >= rows / page) { ids[i] = -2; return; }
  if (block % period == period - 1) {
    int off = (block / period) * page + pos % page;
    ids[i] = valid[off] ? rows + off : -2;
  } else {
    ids[i] = block * page + pos % page;
  }
}

extern "C" int map_pages(Stream s, const int* table, const int* lengths,
                         const int* valid, int* ids, int n, int K, int stride,
                         int cols, int rows, int page, int period) {
  page_ids<<<blocks(n), kThreads, 0, s>>>(
      table, lengths, valid, ids, n, K, stride, cols, rows, page, period);
  return int(cudaGetLastError());
}
