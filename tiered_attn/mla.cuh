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

__device__ float fp4_value(int code) {
  int mag = code & 7;
  float x = mag < 2 ? 0.5f * mag : float(2 + (mag & 1)) * float(1 << (mag / 2 - 1)) * 0.5f;
  return code & 8 ? -x : x;
}

// Shared K=V in V4.1. The raw window uses E4M3 and E8M0 scales.
// The host pool stores two E2M1 values per byte and one E4M3 scale per 16.
__device__ float mixed_value(const BF* row, int col, bool compressed) {
  auto bytes = reinterpret_cast<const unsigned char*>(row);
  if (!compressed) {
    float x = __half2float(__nv_cvt_fp8_to_halfraw(bytes[col], __NV_E4M3));
    return x * exp2f(float(bytes[512 + col / 32]) - 127.f);
  }
  int code = (bytes[col / 2] >> (4 * (col & 1))) & 15;
  float scale = __half2float(__nv_cvt_fp8_to_halfraw(bytes[256 + col / 16], __NV_E4M3));
  return fp4_value(code) * scale;
}

// Each lane reads one FP4 group (8 bytes plus a scale) from mapped memory.
// E2M1 * E4M3 is exactly representable in BF16 for finite inputs.
__global__ void gather_v41(const BF* host, BF* dst, const int* admitted, int count) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (i >= count || admitted[i] < 0) return;
  int lane = threadIdx.x % 32;
  auto src = reinterpret_cast<const unsigned char*>(host + size_t(admitted[i]) * 144);
  uint2 bits = reinterpret_cast<const uint2*>(src)[lane];
  float scale = __half2float(__nv_cvt_fp8_to_halfraw(src[256 + lane], __NV_E4M3));
  auto out = reinterpret_cast<int4*>(dst + size_t(i) * 512);
#pragma unroll
  for (int word = 0; word < 2; ++word) {
    unsigned codes = word ? bits.y : bits.x;
    alignas(16) BF group[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      group[j] = __float2bfloat16(fp4_value((codes >> (4 * j)) & 15) * scale);
    out[lane * 2 + word] = *reinterpret_cast<const int4*>(group);
  }
}

template <bool Packed, int R, bool Mixed = false, bool Expanded = false>
__global__ void mla_partial(const BF* q, const BF* hot_kv, const BF* host,
                            const BF* stage, const int* route, float* parts,
                            int H, int K, int hot, int cold, int* stats,
                            int direct, float scale, int split_rows) {
  constexpr int Width = Mixed ? 264 : (Packed ? 328 : 576);
  constexpr int ColdWidth = Mixed ? 144 : Width;
  constexpr int Q = Mixed ? 16 : 18;
  constexpr int Rotary = Packed ? 264 : 512;
  constexpr int Tile = 16;
  __shared__ __align__(16) BF tile[Tile][Expanded ? 512 : Width];
  __shared__ int valid[Tile];
  int b = blockIdx.z;
  int first = blockIdx.y * (8 * R) + threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  float query[R][Q] = {}, acc[R][16] = {}, peak[R], denom[R] = {};
#pragma unroll
  for (int t = 0; t < R; ++t) {
    peak[t] = -INFINITY;
    int head = first + 8 * t;
    if (head >= H) continue;
    const BF* src = q + (size_t(b) * H + head) * (32 * Q);
#pragma unroll
    for (int j = 0; j < Q; ++j) query[t][j] = float(src[lane + 32 * j]);
  }
  int stop = min(K, (int(blockIdx.x) + 1) * split_rows);
  for (int start = blockIdx.x * split_rows; start < stop; start += Tile) {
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
      const bool compressed = Mixed && (tag < 0 || tag >= hot);
      const bool expanded = Expanded && tag >= hot;
      if (lane == 0) valid[r] = tag == kSkip ? 0 : (expanded ? 3 : compressed ? 2 : 1);
      if (tag == kSkip) continue;
      const BF* src;
      if (tag < 0) src = host + size_t(~tag) * ColdWidth;
      else if (tag < hot) src = hot_kv + size_t(tag) * Width;
      else src = stage + size_t(tag - hot) * (Expanded ? 512 : ColdWidth);
      for (int j = lane; j < (expanded ? 512 : compressed ? ColdWidth : Width) / 8; j += 32)
        reinterpret_cast<int4*>(tile[r])[j] = reinterpret_cast<const int4*>(src)[j];
    }
    __syncthreads();
    for (int r = 0; r < Tile; ++r) {
      if (!valid[r]) continue;
      float kv[Q];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = lane + j * 32;
        if constexpr (Mixed)
          kv[j] = Expanded && valid[r] == 3 ? float(tile[r][col])
                                            : mixed_value(tile[r], col, valid[r] == 2);
        else kv[j] = latent<Packed>(tile[r], col);
      }
      if constexpr (!Mixed) {
        kv[16] = float(tile[r][Rotary + lane]);
        kv[17] = float(tile[r][Rotary + lane + 32]);
      }
#pragma unroll
      for (int t = 0; t < R; ++t) {
        if (first + 8 * t >= H) continue;
        float dot = 0;
#pragma unroll
        for (int j = 0; j < Q; ++j) dot = fmaf(query[t][j], kv[j], dot);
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
                   int cold, int width, int direct, int group, float scale, const float* sink, int split_rows, int expand) {
  int splits = (K + split_rows - 1) / split_rows;
  dim3 grid(splits, (H + group - 1) / group, B);
#define MLA_TILE(P, R, M, E) mla_partial<P, R, M, E><<<grid, kThreads, 0, s>>>( \
    q, hot_kv, host, stage, route, parts, H, K, hot, cold, stats, direct, scale, split_rows)
#define MLA_GROUP(P, M, E) switch (group) { \
  case 8: MLA_TILE(P, 1, M, E); break; \
  case 16: MLA_TILE(P, 2, M, E); break; \
  case 32: MLA_TILE(P, 4, M, E); break; \
  default: return int(cudaErrorInvalidValue); }
  if (width == 576) { MLA_GROUP(false, false, false) }
  else if (width == 328) { MLA_GROUP(true, false, false) }
  else if (width == 144 && sink && expand) { MLA_GROUP(false, true, true) }
  else if (width == 144 && sink) { MLA_GROUP(false, true, false) }
  else return int(cudaErrorInvalidValue);
#undef MLA_GROUP
#undef MLA_TILE
  if (sink) combine<512, true><<<B * H, 512, 0, s>>>(parts, out, lse, splits, sink, H);
  else combine<512><<<B * H, 512, 0, s>>>(parts, out, lse, splits);
  return int(cudaGetLastError());
}
