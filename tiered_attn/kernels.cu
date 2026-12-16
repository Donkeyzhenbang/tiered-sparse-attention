// SPDX-License-Identifier: MIT
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <climits>
#include <cmath>
#include <cstdint>

using BF = __nv_bfloat16;
using Stream = cudaStream_t;

constexpr int kThreads = 256;
constexpr int kSkip = INT_MAX;
constexpr int kSplit = 128;

// tags: [0,hot) hot, [hot,hot+budget) staged, ~cold_id direct, INT_MAX padding.
// The hash table has room for twice as many keys as there are references.
// Keys are published atomically. No thread reads a count until the next launch.
__global__ void classify(const int* ids, int n, int hot, int cold, int mask,
                         int* keys, int* counts, int* tags, int* stats) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = ids[i];
  if (row < 0 || row >= hot + cold) {
    tags[i] = kSkip;
    if (row != -1) atomicAdd(stats + 3, 1);
    return;
  }
  if (row < hot) {
    tags[i] = row;
    return;
  }
  int c = row - hot;
  // Fold high page bits down before masking for strided row IDs.
  unsigned h = unsigned(c);
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  h = (h ^ (h >> 16)) & mask;
  while (true) {
    int old = atomicCAS(keys + h, -1, c);
    if (old == -1 || old == c) {
      atomicAdd(counts + h, 1);
      tags[i] = ~int(h);
      return;
    }
    h = (h + 1) & mask;
  }
}

// Identical metadata for the two bounded policies. In "first" mode a unique
// key is admitted in atomic reservation order, independent of its frequency.
__global__ void admit(const int* keys, const int* counts, int* slots,
                      int* admitted, int* stats, int size, int budget, int* hist) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= size || keys[h] < 0) return;
  int slot = atomicAdd(stats, 1);
  const int freq = counts[h];
  atomicAdd(stats + 1, freq);
  if (hist) {
    atomicAdd(hist + freq, 1);
    atomicMax(hist, freq);  // bucket zero holds the maximum observed count
  } else if (slot < budget) {
    slots[h] = slot;
    admitted[slot] = keys[h];
    atomicAdd(stats + 2, freq);
  }
}

// Turn the frequency histogram into starting slots in descending count order.
// Visit only populated range [min_freq, max_freq], including counts > 256.
// Ties reserve distinct slots atomically. A different tie winner cannot change
// attention order: the original route is read in place after remapping.
__global__ void offsets(int* hist, int min_freq) {
  using Scan = cub::BlockScan<int, kThreads>;
  __shared__ typename Scan::TempStorage scratch;
  int base = 0;
  for (int top = hist[0]; top >= min_freq; top -= kThreads) {
    int f = top - int(threadIdx.x);
    int count = f >= min_freq ? hist[f] : 0;
    int before, total;
    Scan(scratch).ExclusiveSum(count, before, total);
    if (f >= min_freq) hist[f] = base + before;
    base += total;
    __syncthreads();
  }
}

__global__ void select_ranked(int* hist, const int* keys, const int* counts,
                              int* slots, int* admitted, int* stats, int size,
                              int budget, int min_freq) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= size || counts[h] < min_freq) return;
  int slot = atomicAdd(hist + counts[h], 1);
  if (slot >= budget) return;
  slots[h] = slot;
  admitted[slot] = keys[h];
  atomicAdd(stats + 2, counts[h]);
}

__global__ void remap(int* tags, const int* keys, const int* slots, int n, int hot) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || tags[i] >= 0) return;
  int h = ~tags[i];
  tags[i] = slots[h] < 0 ? ~keys[h] : hot + slots[h];
}

// One warp per row. Pinned host storage is mapped once at plan creation.
__global__ void gather(const BF* host, BF* dst, const int* admitted, int count,
                       int width) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= count) return;
  int c = admitted[i];
  if (c < 0) return;
  auto src = reinterpret_cast<const int4*>(host + size_t(c) * width);
  auto out = reinterpret_cast<int4*>(dst + size_t(i) * width);
  for (int j = threadIdx.x % 32; j < width / 8; j += 32) out[j] = src[j];
}

__device__ float sum_warp(float x) {
#pragma unroll
  for (int s = 16; s; s >>= 1) x += __shfl_xor_sync(0xffffffff, x, s);
  return x;
}

// One CTA per (query, a group of heads, 128 references). All warps reuse
// each host load through shared memory. Each warp holds R independent head states.
template <int D, bool Direct, int R>
__global__ void partial(const BF* q, const BF* hot_kv, const BF* host,
                        const BF* stage, const int* route, float* parts,
                        int H, int K, int hot, int cold, int* stats) {
  constexpr int W = D / 32;
  __shared__ __align__(16) BF tile[32][2 * D];
  __shared__ int valid[32];
  int b = blockIdx.z, first = blockIdx.y * (8 * R) + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float query[R][W] = {}, acc[R][W] = {}, m[R], l[R] = {};
#pragma unroll
  for (int t = 0; t < R; ++t) {
    m[t] = -INFINITY;
    int head = first + 8 * t;
    if (head >= H) continue;
#pragma unroll
    for (int j = 0; j < W; ++j)
      query[t][j] = float(q[(size_t(b) * H + head) * D + lane + j * 32]) * rsqrtf(float(D));
  }
  int stop = min(K, (int(blockIdx.x) + 1) * kSplit);
  for (int start = int(blockIdx.x) * kSplit; start < stop; start += 32) {
    for (int r = threadIdx.x / 32; r < 32; r += 8) {
      int pos = start + r;
      int tag = pos < stop ? route[b * K + pos] : kSkip;
      if constexpr (Direct) {
        if (pos < stop && (tag < 0 || tag >= hot + cold)) {
          if (tag != -1 && lane == 0 && blockIdx.y == 0) atomicAdd(stats + 3, 1);
          tag = kSkip;
        } else if (pos < stop && tag >= hot) {
          tag = ~(tag - hot);
        }
      }
      if (lane == 0) valid[r] = tag != kSkip;
      if (tag == kSkip) continue;
      const BF* src;
      if (tag < 0) src = host + size_t(~tag) * 2 * D;
      else if (tag < hot) src = hot_kv + size_t(tag) * 2 * D;
      else src = stage + size_t(tag - hot) * 2 * D;
      if (lane < 2 * D / 8)
        reinterpret_cast<int4*>(tile[r])[lane] = reinterpret_cast<const int4*>(src)[lane];
    }
    __syncthreads();
    for (int r = 0; r < 32; ++r) {
      if (!valid[r]) continue;
      float key[W], value[W];
#pragma unroll
      for (int j = 0; j < W; ++j) {
        key[j] = float(tile[r][lane + j * 32]);
        value[j] = float(tile[r][D + lane + j * 32]);
      }
#pragma unroll
      for (int t = 0; t < R; ++t) {
        if (first + 8 * t >= H) continue;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < W; ++j)
          dot = fmaf(query[t][j], key[j], dot);
        dot = sum_warp(dot);
        float peak = fmaxf(m[t], dot);
        float a = __expf(m[t] - peak), p = __expf(dot - peak);
#pragma unroll
        for (int j = 0; j < W; ++j)
          acc[t][j] = acc[t][j] * a + p * value[j];
        l[t] = l[t] * a + p;
        m[t] = peak;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < R; ++t) {
    int head = first + 8 * t;
    if (head >= H) continue;
    float* part = parts + ((size_t(b) * H + head) * gridDim.x + blockIdx.x) * (D + 1);
#pragma unroll
    for (int j = 0; j < W; ++j)
      part[lane + j * 32] = l[t] ? acc[t][j] / l[t] : 0;
    if (lane == 0) part[D] = l[t] ? m[t] + logf(l[t]) : -INFINITY;
  }
}

template <int D, bool Sink = false>
__global__ void combine(const float* parts, float* out, float* lse, int splits,
                        const float* sink = nullptr, int heads = 0) {
  const int bh = blockIdx.x, d = threadIdx.x;
  float m = -INFINITY, l = 0, numerator = 0;
  // One virtual position with a zero value per head, counted only at merge.
  if constexpr (Sink) {
    m = sink[bh % heads];
    l = m == -INFINITY ? 0 : 1;
  }
  for (int i = 0; i < splits; ++i) {
    const float* part = parts + (size_t(bh) * splits + i) * (D + 1);
    const float x = part[D];
    if (x == -INFINITY) continue;
    float peak = fmaxf(m, x);
    float a = __expf(m - peak), p = __expf(x - peak);
    numerator = numerator * a + p * part[d];
    l = l * a + p;
    m = peak;
  }
  out[size_t(bh) * D + d] = l ? numerator / l : 0;
  if (d == 0) lse[bh] = l ? m + logf(l) : -INFINITY;
}

static int blocks(int n) { return (n + kThreads - 1) / kThreads; }

extern "C" int mapped(void* host, void** device) {
  return int(cudaHostGetDevicePointer(device, host, 0));
}

#include "mla.cuh"

extern "C" int plan(Stream s, const int* ids, int* keys, int* counts, int* tags,
                    int* slots, int* admitted, int* stats, int* hist,
                    const BF* host, BF* stage, int n, int hot, int cold,
                    int size, int budget, int width, int min_freq, int expand) {
  classify<<<blocks(n), kThreads, 0, s>>>(ids, n, hot, cold, size - 1, keys, counts, tags, stats);
  admit<<<blocks(size), kThreads, 0, s>>>(keys, counts, slots, admitted, stats, size, budget, hist);
  if (hist) {
    offsets<<<1, kThreads, 0, s>>>(hist, min_freq);
    select_ranked<<<blocks(size), kThreads, 0, s>>>(hist, keys, counts, slots, admitted, stats, size, budget, min_freq);
  }
  remap<<<blocks(n), kThreads, 0, s>>>(tags, keys, slots, n, hot);
  if (expand) gather_v41<<<blocks(budget * 32), kThreads, 0, s>>>(host, stage, admitted, budget);
  else gather<<<blocks(budget * 32), kThreads, 0, s>>>(host, stage, admitted, budget, width);
  return int(cudaGetLastError());
}

template <int D, bool Direct, int R>
void run(Stream s, const BF* q, const BF* hot_kv, const BF* host, const BF* stage,
         const int* route, float* parts, float* out, float* lse, int* stats,
         int B, int H, int K, int hot, int cold) {
  int splits = (K + kSplit - 1) / kSplit;
  dim3 grid(splits, (H + 8 * R - 1) / (8 * R), B);
  partial<D, Direct, R><<<grid, kThreads, 0, s>>>(q, hot_kv, host, stage, route, parts, H, K, hot, cold, stats);
  combine<D><<<B * H, D, 0, s>>>(parts, out, lse, splits);
}

extern "C" int attention(Stream s, const BF* q, const BF* hot_kv, const BF* host,
                         const BF* stage, const int* route, float* parts,
                         float* out, float* lse, int* stats, int B, int H, int K,
                         int hot, int cold, int d, int direct, int group) {
#define RUN(D, A, R) run<D, A, R>(s, q, hot_kv, host, stage, route, parts, out, lse, stats, B, H, K, hot, cold)
#define DISPATCH(D, A) switch (group) { \
  case 8: RUN(D, A, 1); break; \
  case 16: RUN(D, A, 2); break; \
  case 32: RUN(D, A, 4); break; \
  case 64: RUN(D, A, 8); break; \
  default: return int(cudaErrorInvalidValue); }
  if (d == 64) {
    if (direct) { DISPATCH(64, true) } else { DISPATCH(64, false) }
  } else {
    if (direct) { DISPATCH(128, true) } else { DISPATCH(128, false) }
  }
#undef DISPATCH
#undef RUN
  return int(cudaGetLastError());
}


#include "pages.cuh"
