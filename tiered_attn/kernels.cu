// SPDX-License-Identifier: MIT
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>

using BF = __nv_bfloat16;
using Score = unsigned long long;
using Stream = cudaStream_t;

constexpr int kThreads = 256;
constexpr int kSkip = INT_MAX;
constexpr int kSplit = 128;

// tags: [0,hot) hot, [hot,hot+budget) staged, ~cold_id direct, INT_MAX padding.
// The hash table has room for twice as many keys as there are references.
// Keys are published atomically. No thread reads a count until the next launch.
__global__ void classify(const int* ids, int n, int hot, int cold, int mask,
                         int* keys, Score* score, int* tags, int* stats) {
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
  unsigned h = (unsigned(c) * 2654435761u) & mask;
  while (true) {
    int old = atomicCAS(keys + h, -1, c);
    if (old == -1 || old == c) {
      // Packed score sorts by descending frequency then ascending physical ID.
      Score delta = 1ull << 32;
      if (old == -1) delta += unsigned(INT_MAX - c);
      atomicAdd(score + h, delta);
      tags[i] = ~int(h);
      return;
    }
    h = (h + 1) & mask;
  }
}

// Identical metadata for the two bounded policies. In "first" mode a unique
// key is admitted in atomic reservation order, independent of its frequency.
__global__ void admit(const int* keys, const Score* score, int* slots,
                      int* admitted, int* stats, int size, int budget, bool ranked) {
  int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= size || keys[h] < 0) return;
  int slot = atomicAdd(stats, 1);
  const int freq = int(score[h] >> 32);
  atomicAdd(stats + 1, freq);
  if (!ranked && slot < budget) {
    slots[h] = slot;
    admitted[slot] = keys[h];
    atomicAdd(stats + 2, freq);
  }
}

__global__ void select_ranked(const int64_t* indices, const int* keys,
                              const Score* score, int* slots, int* admitted,
                              int* stats, int budget, int min_freq) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= budget) return;
  int h = int(indices[i]);
  if (keys[h] < 0 || int(score[h] >> 32) < min_freq) return;
  slots[h] = i;
  admitted[i] = keys[h];
  atomicAdd(stats + 2, int(score[h] >> 32));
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

// One CTA per (query, up to eight heads, 128 references). All warps reuse
// each host load through shared memory. One warp reduces a head in FP32.
template <int D, bool Direct>
__global__ void partial(const BF* q, const BF* hot_kv, const BF* host,
                        const BF* stage, const int* route, float* parts,
                        int H, int K, int hot, int cold, int* stats) {
  constexpr int W = D / 32;
  __shared__ __align__(16) BF tile[32][2 * D];
  __shared__ int valid[32];
  int b = blockIdx.z, head = blockIdx.y * 8 + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  int bh = b * H + head;
  float query[W] = {}, acc[W] = {};
  if (head < H) {
#pragma unroll
    for (int j = 0; j < W; ++j)
      query[j] = float(q[size_t(bh) * D + lane + j * 32]) * rsqrtf(float(D));
  }
  float m = -INFINITY, l = 0;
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
    if (head < H) {
      for (int r = 0; r < 32; ++r) {
        if (!valid[r]) continue;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < W; ++j)
          dot = fmaf(query[j], float(tile[r][lane + j * 32]), dot);
        dot = sum_warp(dot);
        float peak = fmaxf(m, dot);
        float a = __expf(m - peak), p = __expf(dot - peak);
#pragma unroll
        for (int j = 0; j < W; ++j)
          acc[j] = acc[j] * a + p * float(tile[r][D + lane + j * 32]);
        l = l * a + p;
        m = peak;
      }
    }
    __syncthreads();
  }
  if (head >= H) return;
  float* part = parts + (size_t(bh) * gridDim.x + blockIdx.x) * (D + 1);
#pragma unroll
  for (int j = 0; j < W; ++j) part[lane + j * 32] = l ? acc[j] / l : 0;
  if (lane == 0) part[D] = l ? m + logf(l) : -INFINITY;
}

template <int D>
__global__ void combine(const float* parts, float* out, float* lse, int splits) {
  const int bh = blockIdx.x, d = threadIdx.x;
  float m = -INFINITY, l = 0, numerator = 0;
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

extern "C" int plan(Stream s, const int* ids, int* keys, Score* score, int* tags,
                    int* slots, int* admitted, int* stats, int n, int hot,
                    int cold, int size, int budget, int ranked) {
  classify<<<blocks(n), kThreads, 0, s>>>(ids, n, hot, cold, size - 1, keys, score, tags, stats);
  admit<<<blocks(size), kThreads, 0, s>>>(keys, score, slots, admitted, stats, size, budget, ranked);
  return int(cudaGetLastError());
}

extern "C" int stage_rows(Stream s, const int64_t* indices, const int* keys,
                          const Score* score, int* tags, int* slots, int* admitted,
                          int* stats, const BF* host, BF* stage,
                          int n, int hot, int budget, int width, int min_freq) {
  if (indices)
    select_ranked<<<blocks(budget), kThreads, 0, s>>>(indices, keys, score, slots, admitted, stats, budget, min_freq);
  remap<<<blocks(n), kThreads, 0, s>>>(tags, keys, slots, n, hot);
  gather<<<blocks(budget * 32), kThreads, 0, s>>>(host, stage, admitted, budget, width);
  return int(cudaGetLastError());
}

template <int D, bool Direct>
void run(Stream s, const BF* q, const BF* hot_kv, const BF* host, const BF* stage,
         const int* route, float* parts, float* out, float* lse, int* stats,
         int B, int H, int K, int hot, int cold) {
  int splits = (K + kSplit - 1) / kSplit;
  dim3 grid(splits, (H + 7) / 8, B);
  partial<D, Direct><<<grid, kThreads, 0, s>>>(q, hot_kv, host, stage, route, parts, H, K, hot, cold, stats);
  combine<D><<<B * H, D, 0, s>>>(parts, out, lse, splits);
}

extern "C" int attention(Stream s, const BF* q, const BF* hot_kv, const BF* host,
                         const BF* stage, const int* route, float* parts,
                         float* out, float* lse, int* stats, int B, int H, int K,
                         int hot, int cold, int d, int direct) {
#define RUN(D, A) run<D, A>(s, q, hot_kv, host, stage, route, parts, out, lse, stats, B, H, K, hot, cold)
  if (d == 64) {
    if (direct) RUN(64, true); else RUN(64, false);
  } else {
    if (direct) RUN(128, true); else RUN(128, false);
  }
#undef RUN
  return int(cudaGetLastError());
}
