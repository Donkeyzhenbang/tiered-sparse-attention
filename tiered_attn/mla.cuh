// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_fp8.h>

// One post-RoPE token is [512 latent, 64 rotary]. Packed V3.2 stores
// E4M3 values, four inline FP32 scale factors and a BF16 rotary tail.
template <bool Packed>
__device__ float latent(const BF* row, int col) {
  if constexpr (Packed) {
    auto bytes = reinterpret_cast<const unsigned char*>(row);
    auto scales = reinterpret_cast<const float*>(bytes + 512);
    __half value = __nv_cvt_fp8_to_halfraw(bytes[col], __NV_E4M3);
    return __half2float(value) * scales[col / 128];
  } else {
    return float(row[col]);
  }
}

template <bool Packed, int R>
__global__ void mla_partial(const BF* q, const BF* hot_kv, const BF* host,
                            const BF* stage, const int* route, float* parts,
                            int H, int K, int hot, int cold, int* stats,
                            int direct, float scale) {
  constexpr int Width = Packed ? 328 : 576;
  constexpr int Rotary = Packed ? 264 : 512;
  constexpr int Tile = 16;
  __shared__ __align__(16) BF tile[Tile][Width];
  __shared__ int valid[Tile];
  int b = blockIdx.z;
  int first = blockIdx.y * (8 * R) + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float query[R][18] = {}, acc[R][16] = {}, peak[R], denom[R] = {};
#pragma unroll
  for (int t = 0; t < R; ++t) {
    peak[t] = -INFINITY;
    int head = first + 8 * t;
    if (head >= H) continue;
    const BF* src = q + (size_t(b) * H + head) * 576;
#pragma unroll
    for (int j = 0; j < 18; ++j) query[t][j] = float(src[lane + 32 * j]);
  }
  int stop = min(K, (int(blockIdx.x) + 1) * kSplit);
  for (int start = blockIdx.x * kSplit; start < stop; start += Tile) {
    for (int r = threadIdx.x / 32; r < Tile; r += 8) {
      int pos = start + r;
      int tag = pos < stop ? route[b * K + pos] : kSkip;
      if (direct && pos < stop) {
        if (tag < 0 || tag >= hot + cold) {
          if (tag != -1 && lane == 0 && blockIdx.y == 0) atomicAdd(stats + 3, 1);
          tag = kSkip;
        } else if (tag >= hot) {
          tag = ~(tag - hot);
        }
      }
      if (lane == 0) valid[r] = tag != kSkip;
      if (tag == kSkip) continue;
      const BF* src;
      if (tag < 0) src = host + size_t(~tag) * Width;
      else if (tag < hot) src = hot_kv + size_t(tag) * Width;
      else src = stage + size_t(tag - hot) * Width;
      for (int j = lane; j < Width / 8; j += 32)
        reinterpret_cast<int4*>(tile[r])[j] = reinterpret_cast<const int4*>(src)[j];
    }
    __syncthreads();
    for (int r = 0; r < Tile; ++r) {
      if (!valid[r]) continue;
      float kv[18];
#pragma unroll
      for (int j = 0; j < 16; ++j) kv[j] = latent<Packed>(tile[r], lane + j * 32);
      kv[16] = float(tile[r][Rotary + lane]);
      kv[17] = float(tile[r][Rotary + lane + 32]);
#pragma unroll
      for (int t = 0; t < R; ++t) {
        if (first + 8 * t >= H) continue;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 18; ++j) dot = fmaf(query[t][j], kv[j], dot);
        dot = sum_warp(dot) * scale;
        float m = fmaxf(peak[t], dot);
        float a = __expf(peak[t] - m), p = __expf(dot - m);
#pragma unroll
        for (int j = 0; j < 16; ++j) acc[t][j] = acc[t][j] * a + p * kv[j];
        denom[t] = denom[t] * a + p;
        peak[t] = m;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < R; ++t) {
    int head = first + t * 8;
    if (head >= H) continue;
    float* part = parts + ((size_t(b) * H + head) * gridDim.x + blockIdx.x) * 513;
#pragma unroll
    for (int j = 0; j < 16; ++j)
      part[lane + j * 32] = denom[t] ? acc[t][j] / denom[t] : 0;
    if (!lane) part[512] = denom[t] ? peak[t] + logf(denom[t]) : -INFINITY;
  }
}

extern "C" int mla(Stream s, const BF* q, const BF* hot_kv, const BF* host,
                   const BF* stage, const int* route, float* parts, float* out,
                   float* lse, int* stats, int B, int H, int K, int hot,
                   int cold, int width, int direct, int group, float scale) {
  int splits = (K + kSplit - 1) / kSplit;
  dim3 grid(splits, (H + group - 1) / group, B);
#define MLA_TILE(P, R) mla_partial<P, R><<<grid, kThreads, 0, s>>>( \
    q, hot_kv, host, stage, route, parts, H, K, hot, cold, stats, direct, scale)
#define MLA_GROUP(P) switch (group) { \
  case 8: MLA_TILE(P, 1); break; \
  case 16: MLA_TILE(P, 2); break; \
  case 32: MLA_TILE(P, 4); break; \
  default: return int(cudaErrorInvalidValue); }
  if (width == 576) { MLA_GROUP(false) }
  else if (width == 328) { MLA_GROUP(true) }
  else return int(cudaErrorInvalidValue);
#undef MLA_GROUP
#undef MLA_TILE
  combine<512><<<B * H, 512, 0, s>>>(parts, out, lse, splits);
  return int(cudaGetLastError());
}
