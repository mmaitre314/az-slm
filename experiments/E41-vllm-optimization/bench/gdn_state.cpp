// One decode step of the Gated DeltaNet recurrence for many requests: vLLM's kernel against other ways to walk through the state.
// State of one head: 128 (key index) x 128 (value index). One request has 32 heads in each of 30 layers.
//   current   vLLM: 4 columns blocks of 32 values, each walked down twice with a step of one row (fla.cpp, decode kernel)
//   rows      the same two passes, but row by row
//   lazy      one pass per step: apply the update of the previous token and compute both products while the row is in registers
//   replay    ReplaySSM: read the checkpoint, keep the last updates in a small buffer, write the state every 16th step
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
constexpr int D = 128, HEADS = 32, LAYERS = 30, W = 16;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
typedef uint16_t bf16;
static long PF = 0;  // software prefetch distance in bytes; 0: none
#define PREF(p) if (PF) for (int l_ = 0; l_ < (int)(D * sizeof(S)); l_ += 64) _mm_prefetch((const char*)(p) + PF + l_, _MM_HINT_T0);
static inline __m512 bf2ps(__m256i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16)); }
template <class S> static inline void load2(const S* p, __m512& a, __m512& b);
template <> inline void load2<float>(const float* p, __m512& a, __m512& b) { a = _mm512_loadu_ps(p); b = _mm512_loadu_ps(p + 16); }
template <> inline void load2<bf16>(const bf16* p, __m512& a, __m512& b) { a = bf2ps(_mm256_loadu_si256((const __m256i*)p)); b = bf2ps(_mm256_loadu_si256((const __m256i*)(p + 16))); }
template <class S> static inline void store2(S* p, __m512 a, __m512 b);
template <> inline void store2<float>(float* p, __m512 a, __m512 b) { _mm512_storeu_ps(p, a); _mm512_storeu_ps(p + 16, b); }
template <> inline void store2<bf16>(bf16* p, __m512 a, __m512 b) { _mm512_storeu_si512(p, (__m512i)_mm512_cvtne2ps_pbh(b, a)); }

struct Tok { alignas(64) float q[D], k[D], v[D]; float g, beta, scale; };  // q and k are normalized

template <class S> static void current(S* st, const Tok& t, float* o) {  // same operations as fused_sigmoid_gating_delta_rule_update_kernel_impl
  const __m512 g = _mm512_set1_ps(t.g), beta = _mm512_set1_ps(t.beta), sc = _mm512_set1_ps(t.scale);
  for (int c = 0; c < D; c += 32) {
    __m512 m0 = _mm512_setzero_ps(), m1 = m0;
    for (int d = 0; d < D; ++d) {
      const __m512 k = _mm512_set1_ps(t.k[d]); __m512 a, b; load2<S>(st + d * D + c, a, b);
      m0 = _mm512_add_ps(m0, _mm512_mul_ps(_mm512_mul_ps(a, g), k)); m1 = _mm512_add_ps(m1, _mm512_mul_ps(_mm512_mul_ps(b, g), k));
    }
    const __m512 d0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(t.v + c), m0), beta), d1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(t.v + c + 16), m1), beta);
    __m512 o0 = _mm512_setzero_ps(), o1 = o0;
    for (int d = 0; d < D; ++d) {
      const __m512 k = _mm512_set1_ps(t.k[d]), q = _mm512_set1_ps(t.q[d]); __m512 a, b; load2<S>(st + d * D + c, a, b);
      a = _mm512_add_ps(_mm512_mul_ps(a, g), _mm512_mul_ps(k, d0)); b = _mm512_add_ps(_mm512_mul_ps(b, g), _mm512_mul_ps(k, d1));
      o0 = _mm512_add_ps(o0, _mm512_mul_ps(_mm512_mul_ps(a, q), sc)); o1 = _mm512_add_ps(o1, _mm512_mul_ps(_mm512_mul_ps(b, q), sc));
      store2<S>(st + d * D + c, a, b);
    }
    _mm512_store_ps(o + c, o0); _mm512_store_ps(o + c + 16, o1);
  }
}
template <class S> static void rows(S* st, const Tok& t, float* o) {
  __m512 m[8], dt[8], oo[8]; const __m512 g = _mm512_set1_ps(t.g), beta = _mm512_set1_ps(t.beta), sc = _mm512_set1_ps(t.scale);
  for (int j = 0; j < 8; ++j) m[j] = oo[j] = _mm512_setzero_ps();
  for (int d = 0; d < D; ++d) { const __m512 k = _mm512_set1_ps(t.k[d]); PREF(st + d * D)
#pragma GCC unroll 4
    for (int j = 0; j < 8; j += 2) { __m512 a, b; load2<S>(st + d * D + j * 16, a, b); m[j] = _mm512_fmadd_ps(a, k, m[j]); m[j + 1] = _mm512_fmadd_ps(b, k, m[j + 1]); } }
  for (int j = 0; j < 8; ++j) dt[j] = _mm512_mul_ps(_mm512_fnmadd_ps(m[j], g, _mm512_load_ps(t.v + j * 16)), beta);
  for (int d = 0; d < D; ++d) { const __m512 k = _mm512_set1_ps(t.k[d]), q = _mm512_set1_ps(t.q[d]);
#pragma GCC unroll 4
    for (int j = 0; j < 8; j += 2) { __m512 a, b; load2<S>(st + d * D + j * 16, a, b);
      a = _mm512_fmadd_ps(a, g, _mm512_mul_ps(k, dt[j])); b = _mm512_fmadd_ps(b, g, _mm512_mul_ps(k, dt[j + 1]));
      oo[j] = _mm512_fmadd_ps(a, q, oo[j]); oo[j + 1] = _mm512_fmadd_ps(b, q, oo[j + 1]); store2<S>(st + d * D + j * 16, a, b); } }
  for (int j = 0; j < 8; ++j) _mm512_store_ps(o + j * 16, _mm512_mul_ps(oo[j], sc));
}
struct Pend { alignas(64) float k[D], d[D]; float g; };  // the update that the state still misses
static inline void finish(const Tok& t, const float* km, const float* qm, float qk, float* dt, float* o) {  // from S'k and S'q to the update and the output
  const __m512 g = _mm512_set1_ps(t.g), beta = _mm512_set1_ps(t.beta), sc = _mm512_set1_ps(t.scale), vqk = _mm512_set1_ps(qk);
  for (int c = 0; c < D; c += 16) {
    const __m512 dd = _mm512_mul_ps(_mm512_fnmadd_ps(_mm512_load_ps(km + c), g, _mm512_load_ps(t.v + c)), beta);
    _mm512_store_ps(dt + c, dd);
    _mm512_store_ps(o + c, _mm512_mul_ps(sc, _mm512_fmadd_ps(_mm512_load_ps(qm + c), g, _mm512_mul_ps(vqk, dd))));
  }
}
static inline float dot(const float* a, const float* b) { __m512 s = _mm512_setzero_ps(); for (int c = 0; c < D; c += 16) s = _mm512_fmadd_ps(_mm512_load_ps(a + c), _mm512_load_ps(b + c), s); return _mm512_reduce_add_ps(s); }
template <class S> static void lazy(S* st, Pend& p, const Tok& t, float* o) {
  __m512 m[8], n[8], dt[8]; for (int j = 0; j < 8; ++j) { m[j] = n[j] = _mm512_setzero_ps(); dt[j] = _mm512_load_ps(p.d + j * 16); }
  const __m512 g = _mm512_set1_ps(p.g);
  for (int d = 0; d < D; ++d) { const __m512 pk = _mm512_set1_ps(p.k[d]), k = _mm512_set1_ps(t.k[d]), q = _mm512_set1_ps(t.q[d]); PREF(st + d * D)
#pragma GCC unroll 4
    for (int j = 0; j < 8; j += 2) { __m512 a, b; load2<S>(st + d * D + j * 16, a, b);
      a = _mm512_fmadd_ps(a, g, _mm512_mul_ps(pk, dt[j])); b = _mm512_fmadd_ps(b, g, _mm512_mul_ps(pk, dt[j + 1]));
      m[j] = _mm512_fmadd_ps(a, k, m[j]); m[j + 1] = _mm512_fmadd_ps(b, k, m[j + 1]); n[j] = _mm512_fmadd_ps(a, q, n[j]); n[j + 1] = _mm512_fmadd_ps(b, q, n[j + 1]);
      store2<S>(st + d * D + j * 16, a, b); } }
  alignas(64) float km[D], qm[D]; for (int j = 0; j < 8; ++j) { _mm512_store_ps(km + j * 16, m[j]); _mm512_store_ps(qm + j * 16, n[j]); }
  finish(t, km, qm, dot(t.q, t.k), p.d, o); memcpy(p.k, t.k, sizeof p.k); p.g = t.g;
}
struct Ring { alignas(64) float k[W][D], d[W][D]; float G[W]; int n; };  // G: log of the decay since the checkpoint
template <class S> static void replay(S* st, Ring& r, const Tok& t, float* o) {
  if (r.n == W) {  // fold the buffer into the checkpoint
    const float GN = r.G[W - 1]; float c[W]; for (int j = 0; j < W; ++j) c[j] = std::exp(GN - r.G[j]); const __m512 g0 = _mm512_set1_ps(std::exp(GN));
    for (int d = 0; d < D; ++d) { __m512 a[8];
      for (int j = 0; j < 8; j += 2) { load2<S>(st + d * D + j * 16, a[j], a[j + 1]); a[j] = _mm512_mul_ps(a[j], g0); a[j + 1] = _mm512_mul_ps(a[j + 1], g0); }
      for (int i = 0; i < W; ++i) { const __m512 k = _mm512_set1_ps(r.k[i][d] * c[i]);
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) a[j] = _mm512_fmadd_ps(k, _mm512_load_ps(r.d[i] + j * 16), a[j]); }
      for (int j = 0; j < 8; j += 2) store2<S>(st + d * D + j * 16, a[j], a[j + 1]); }
    r.n = 0;
  }
  __m512 m[8], n[8]; for (int j = 0; j < 8; ++j) m[j] = n[j] = _mm512_setzero_ps();
  for (int d = 0; d < D; ++d) { const __m512 k = _mm512_set1_ps(t.k[d]), q = _mm512_set1_ps(t.q[d]); PREF(st + d * D)
#pragma GCC unroll 4
    for (int j = 0; j < 8; j += 2) { __m512 a, b; load2<S>(st + d * D + j * 16, a, b);
      m[j] = _mm512_fmadd_ps(a, k, m[j]); m[j + 1] = _mm512_fmadd_ps(b, k, m[j + 1]); n[j] = _mm512_fmadd_ps(a, q, n[j]); n[j + 1] = _mm512_fmadd_ps(b, q, n[j + 1]); } }
  const float GN = r.n ? r.G[r.n - 1] : 0.f; const __m512 g0 = _mm512_set1_ps(std::exp(GN));
  for (int j = 0; j < 8; ++j) { m[j] = _mm512_mul_ps(m[j], g0); n[j] = _mm512_mul_ps(n[j], g0); }
  for (int i = 0; i < r.n; ++i) { const float c = std::exp(GN - r.G[i]); const __m512 a = _mm512_set1_ps(c * dot(r.k[i], t.k)), b = _mm512_set1_ps(c * dot(r.k[i], t.q));
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) { const __m512 dd = _mm512_load_ps(r.d[i] + j * 16); m[j] = _mm512_fmadd_ps(a, dd, m[j]); n[j] = _mm512_fmadd_ps(b, dd, n[j]); } }
  alignas(64) float km[D], qm[D]; for (int j = 0; j < 8; ++j) { _mm512_store_ps(km + j * 16, m[j]); _mm512_store_ps(qm + j * 16, n[j]); }
  finish(t, km, qm, dot(t.q, t.k), r.d[r.n], o); memcpy(r.k[r.n], t.k, sizeof t.k); r.G[r.n] = GN + std::log(t.g); ++r.n;
}
template <class S> static void run(const char* name, bool huge) {
  std::mt19937 g(3); std::normal_distribution<float> nd;
  auto token = [&](Tok& t) { float a = 0, b = 0; for (int i = 0; i < D; ++i) { t.q[i] = nd(g); t.k[i] = nd(g); t.v[i] = nd(g); a += t.q[i] * t.q[i]; b += t.k[i] * t.k[i]; }
    for (int i = 0; i < D; ++i) { t.q[i] /= std::sqrt(a); t.k[i] /= std::sqrt(b); } t.g = 0.98f + 0.019f * (g() % 1000) / 1000; t.beta = 0.1f + 0.8f * (g() % 1000) / 1000; t.scale = 1 / std::sqrt(128.f); };
  // correctness: 200 tokens of one head, all variants in the same precision as FP32 'current'
  { std::vector<float> ref(D * D, 0.f); std::vector<S> s[4]; for (auto& x : s) x.assign(D * D, 0); static Pend p; p.g = 1; memset(p.k, 0, sizeof p.k); memset(p.d, 0, sizeof p.d); static Ring r; r.n = 0;
    double e[4] = {}, nrm = 0; alignas(64) float o[5][D]; static Tok t;
    for (int i = 0; i < 200; ++i) { token(t); current<float>(ref.data(), t, o[4]); current<S>(s[0].data(), t, o[0]); rows<S>(s[1].data(), t, o[1]); lazy<S>(s[2].data(), p, t, o[2]); replay<S>(s[3].data(), r, t, o[3]);
      for (int c = 0; c < D; ++c) { nrm += o[4][c] * o[4][c]; for (int v = 0; v < 4; ++v) e[v] += (o[v][c] - o[4][c]) * (o[v][c] - o[4][c]); } }
    printf("%s output error against an FP32 state over 200 tokens (relative): current %.1e, rows %.1e, lazy %.1e, replay %.1e\n", name, std::sqrt(e[0] / nrm), std::sqrt(e[1] / nrm), std::sqrt(e[2] / nrm), std::sqrt(e[3] / nrm)); }
  for (int where = 0; where < 2; ++where) {  // 0: the same few states, in the cache; 1: more memory than the caches hold
    const int T = omp_get_max_threads(); const long N = where ? (sizeof(S) == 4 ? 24000L : 48000L) : 16L * T;  // heads
    S* st = (S*)mmap(0, N * D * D * sizeof(S) + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); st = (S*)(((uintptr_t)st + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1));
    madvise(st, N * D * D * sizeof(S), huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
    std::vector<Tok> toks(64); for (auto& t : toks) token(t);
    Pend* pe = (Pend*)aligned_alloc(64, N * sizeof(Pend)); Ring* ri = (Ring*)aligned_alloc(64, N * sizeof(Ring));
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; ++i) { for (int j = 0; j < D * D; ++j) st[i * D * D + j] = sizeof(S) == 4 ? (S)0.01f : (S)0x3c23; memset(&pe[i], 0, sizeof(Pend)); pe[i].g = 1; memset(&ri[i], 0, sizeof(Ring)); }
    for (int v = 0; v < 4; ++v) {
      const int steps = where ? (v == 3 ? 16 : 5) : 320; double t0 = 0, best = 1e9;
      for (int rep = 0; rep < (where ? 2 : 3); ++rep) {
        for (int s = -1; s < steps; ++s) { if (s == 0) t0 = now();
#pragma omp parallel
          { alignas(64) float o[D];
#pragma omp for schedule(static)
            for (long i = 0; i < N; ++i) { S* x = st + i * D * D; const Tok& t = toks[i & 63]; if (v == 0) current<S>(x, t, o); else if (v == 1) rows<S>(x, t, o); else if (v == 2) lazy<S>(x, pe[i], t, o); else replay<S>(x, ri[i], t, o); } } }
        best = std::min(best, (now() - t0) / steps / N); }
      const char* vn[] = {"current", "rows", "lazy", "replay"};
      printf("%s %-9s %-7s %6.2f us per head x threads  -> %5.2f ms per request and step on 8 such cores\n", name, where ? "memory" : "cache", vn[v], best * T * 1e6, best * T * HEADS * LAYERS / 8 * 1e3); fflush(stdout);
    }
    munmap(st, N * D * D * sizeof(S)); free(pe); free(ri);
  }
}
int main(int argc, char** argv) {
  const bool huge = argc < 2 || atoi(argv[1]); if (argc > 2) PF = atol(argv[2]);
  printf("%d threads, %s pages, prefetch %ld bytes ahead\n", omp_get_max_threads(), huge ? "2 MB" : "4 KB", PF);
  run<float>("FP32", huge); run<bf16>("BF16", huge);
}
