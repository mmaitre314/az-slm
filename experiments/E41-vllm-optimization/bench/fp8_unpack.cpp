// FP8 (E4M3) -> scaled BF16 VNNI unpack: vLLM's current instruction sequence against table lookups.
// Shapes follow vLLM's MoE kernel: one weight block is K x 32 (K = 2048 for the up/gate projection), stored [K/2][32][2].
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <sys/mman.h>
using clk = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }
#define CVT32(a) _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a), 16))

static inline __attribute__((always_inline)) __m512bh ext(__m256i a) {  // CVT_FP8_TO_BF16_EXT, vec.h
  __m512i b16 = _mm512_cvtepi8_epi16(a);
  const __mmask32 nz = _mm512_test_epi16_mask(b16, _mm512_set1_epi16(0x7f));
  b16 = _mm512_ternarylogic_epi32(b16, _mm512_set1_epi16(0x087f), _mm512_set1_epi16(0x0400), 0xea);
  return (__m512bh)_mm512_maskz_slli_epi16(nz, b16, 4);
}
// vLLM: unpack_B(Btmp, packed_B, N, K, ldb, ldb_tmp, scale), gemm_fp8.cpp
static void unpack_cur(uint16_t* out, const uint8_t* in, int K, float scale) {
  const uint16_t* b = (const uint16_t*)in;
  const __m512 vd = _mm512_mul_ps(_mm512_set1_ps(scale), _mm512_castsi512_ps(_mm512_set1_epi32(0x3b800000)));
#pragma GCC unroll 4
  for (int k = 0; k < K / 2; ++k) {
    __m512i b8 = _mm512_loadu_si512(b + k * 32);
    _mm_prefetch((const char*)(b + (k + 64) * 32), _MM_HINT_T0);
    __m512bh h0 = ext(_mm512_extracti32x8_epi32(b8, 0)), h1 = ext(_mm512_extracti32x8_epi32(b8, 1));
    __m512 f0 = CVT32(_mm512_extracti32x8_epi32((__m512i)h0, 0)), f1 = CVT32(_mm512_extracti32x8_epi32((__m512i)h0, 1));
    __m512 f2 = CVT32(_mm512_extracti32x8_epi32((__m512i)h1, 0)), f3 = CVT32(_mm512_extracti32x8_epi32((__m512i)h1, 1));
    f0 = _mm512_mul_ps(f0, vd); f1 = _mm512_mul_ps(f1, vd); f2 = _mm512_mul_ps(f2, vd); f3 = _mm512_mul_ps(f3, vd);
    _mm512_storeu_si512(out + k * 64, (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
    _mm512_storeu_si512(out + k * 64 + 32, (__m512i)_mm512_cvtne2ps_pbh(f3, f2));
  }
}
struct Lut { __m512i lo0, lo1, hi0, hi1; };
// Table of BF16(scale * v) for the 128 magnitudes. exact_subnormals: true value of FP8 subnormals; else the current kernel's value.
static inline Lut make_lut(float scale, bool exact_subnormals) {
  alignas(64) static const auto base = [] {
    struct { alignas(64) float v[2][128]; } t;
    for (int i = 0; i < 128; ++i) {
      int e = i >> 3, m = i & 7;
      t.v[1][i] = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp((float)m, -9);
      t.v[0][i] = i ? std::ldexp(1.f + m / 8.f, e - 7) : 0.f;
    }
    return t;
  }();
  const float* v = base.v[exact_subnormals];
  const __m512 s = _mm512_set1_ps(scale);
  __m512i w[4];
  for (int j = 0; j < 4; ++j)
    w[j] = (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(_mm512_load_ps(v + j * 32 + 16), s), _mm512_mul_ps(_mm512_load_ps(v + j * 32), s));
  Lut l;
  const __m512i q = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
  auto narrow = [&](__m512i a, __m512i b, bool high) {
    __m512i x = high ? _mm512_srli_epi16(a, 8) : _mm512_and_si512(a, _mm512_set1_epi16(0xff));
    __m512i y = high ? _mm512_srli_epi16(b, 8) : _mm512_and_si512(b, _mm512_set1_epi16(0xff));
    return _mm512_permutexvar_epi64(q, _mm512_packus_epi16(x, y));
  };
  l.lo0 = narrow(w[0], w[1], false); l.lo1 = narrow(w[2], w[3], false);
  l.hi0 = narrow(w[0], w[1], true);  l.hi1 = narrow(w[2], w[3], true);
  return l;
}
static void unpack_lut(uint16_t* out, const uint8_t* in, int K, float scale, bool exact) {
  const Lut l = make_lut(scale, exact);
  const __m512i order = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7), sign = _mm512_set1_epi8((char)0x80);
#pragma GCC unroll 4
  for (int k = 0; k < K / 2; ++k) {
    _mm_prefetch((const char*)(in + (k + 64) * 64), _MM_HINT_T0);
    __m512i b = _mm512_permutexvar_epi64(order, _mm512_loadu_si512(in + k * 64));
    __m512i lo = _mm512_permutex2var_epi8(l.lo0, b, l.lo1);
    __m512i hi = _mm512_ternarylogic_epi32(_mm512_permutex2var_epi8(l.hi0, b, l.hi1), b, sign, 0xf8);  // hi | (b & sign)
    _mm512_storeu_si512(out + k * 64, _mm512_unpacklo_epi8(lo, hi));
    _mm512_storeu_si512(out + k * 64 + 32, _mm512_unpackhi_epi8(lo, hi));
  }
}
int main() {
  const int K = 2048, B = 32 * K;  // elements per weight block
  const size_t blocks = (size_t)(1.5 * (1u << 30)) / B;
  uint8_t* w = (uint8_t*)mmap(0, blocks * B, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  madvise(w, blocks * B, MADV_HUGEPAGE);
  std::mt19937_64 g(1);
  for (size_t i = 0; i < blocks * B / 8; ++i) ((uint64_t*)w)[i] = g();
  for (size_t i = 0; i < blocks * B; ++i) if ((w[i] & 0x7f) == 0x7f) w[i] ^= 1;  // no NaN in weights
  std::vector<uint16_t> buf(B * 4 + 64), buf2(B + 64);
  uint16_t* out = (uint16_t*)(((uintptr_t)buf.data() + 63) & ~63ull);
  uint16_t* ref = (uint16_t*)(((uintptr_t)buf2.data() + 63) & ~63ull);
  // same results?
  size_t diff = 0, diff_exact = 0, n = 0;
  for (int b = 0; b < 200; ++b) {
    float s = std::ldexp(1.f + (g() % 1000) / 1000.f, -12 + (int)(g() % 4));
    unpack_cur(ref, w + (size_t)b * B, K, s);
    unpack_lut(out, w + (size_t)b * B, K, s, false);
    for (int i = 0; i < B; ++i) diff += ref[i] != out[i];
    unpack_lut(out, w + (size_t)b * B, K, s, true);
    for (int i = 0; i < B; ++i) diff_exact += ref[i] != out[i];
    n += B;
  }
  printf("values compared %zu, different from vLLM's: %zu (same treatment of subnormals), %zu (exact subnormals)\n", n, diff, diff_exact);
  // speed. scales change every 128 inputs as in the 128 x 128 blocks of the checkpoint
  for (int where = 0; where < 2; ++where) {
    for (int v = 0; v < 2; ++v) {
      double best = 1e9;
      const size_t count = where ? blocks : 4096;
      for (int rep = 0; rep < 5; ++rep) {
        double t = now();
        for (size_t b = 0; b < count; ++b) {
          const uint8_t* src = w + (where ? b : b % 2) * B;
          uint16_t* dst = out + (b % 4) * B;
          for (int k = 0; k < K; k += 128) {
            if (v) unpack_lut(dst + k * 32, src + k * 32, 128, 1e-3f, false);
            else unpack_cur(dst + k * 32, src + k * 32, 128, 1e-3f);
          }
        }
        best = std::min(best, now() - t);
      }
      printf("%-10s %-8s %6.2f ns per 64 weights, %5.1f G weights/s\n", v ? "lookup" : "vLLM", where ? "memory" : "L2", best / (count * B / 64) * 1e9, count * B / best / 1e9);
    }
  }
}
