// Searching the index of Qwen4's sparse attention with AMX, and picking the 512 best. amx_search.py puts it into vLLM.
//   gcc -O3 -march=sapphirerapids -fopenmp -fPIC -c amx_search.c && gcc -shared -o libamx_search.so amx_search.o
//
// Qwen4's sparse attention layers keep one key of 128 BF16 numbers for every 4 tokens. For each token that is computed, every
// earlier key is compared with 4 queries, and the 512 best keys decide which 2,048 tokens the layer looks at. vLLM
// (csrc/cpu/sgl-kernels/paged_mqa_logits.cpp) takes one token after the other and loads all keys again for each of them. This code
// loads 32 keys at a time and compares them with the queries of 8 tokens at once, so keys are loaded once for all tokens of a step.
//
// Copied from bench/e37_scan.c, which also has the benchmark (experiments/E37-context-size).
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define DIM 128
#define HEADS 4
#define GROUP 8   // tokens per group: 32 queries, two tiles
#define KEYS 32   // keys per piece of work: two tiles
#define BEST 512

struct tilecfg { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed));

static inline void transpose16(const char *in, size_t stride, char *out) {  // 16 x 16 pairs of BF16
  __m512i a[16], b[16];
  for (int i = 0; i < 16; i++) a[i] = _mm512_loadu_si512(in + i * stride);
  for (int i = 0; i < 16; i += 2) { b[i] = _mm512_unpacklo_epi32(a[i], a[i + 1]); b[i + 1] = _mm512_unpackhi_epi32(a[i], a[i + 1]); }
  for (int i = 0; i < 16; i += 4)
    for (int j = 0; j < 2; j++) {
      a[i + 2 * j] = _mm512_unpacklo_epi64(b[i + j], b[i + j + 2]);
      a[i + 2 * j + 1] = _mm512_unpackhi_epi64(b[i + j], b[i + j + 2]);
    }
  for (int i = 0; i < 16; i += 8)
    for (int j = 0; j < 4; j++) {
      b[i + j] = _mm512_shuffle_i32x4(a[i + j], a[i + j + 4], 0x88);
      b[i + j + 4] = _mm512_shuffle_i32x4(a[i + j], a[i + j + 4], 0xdd);
    }
  for (int j = 0; j < 8; j++) {
    _mm512_store_si512(out + j * 64, _mm512_shuffle_i32x4(b[j], b[j + 8], 0x88));
    _mm512_store_si512(out + (j + 8) * 64, _mm512_shuffle_i32x4(b[j], b[j + 8], 0xdd));
  }
}

// 32 keys with the queries of up to 8 tokens (always 32 rows of numbers at q); the scores of token t go to out[t] + column
static inline void compare(const char *q, char pack[2][4][1024], float *const *out, long tokens, long column, __mmask16 m0, __mmask16 m1, __m512 factor) {
  float res[32][32] __attribute__((aligned(64)));
  const __m512 zero = _mm512_setzero_ps();
  _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
  for (int d = 0; d < 4; d++) {
    _tile_loadd(4, q + d * 64, DIM * 2);
    _tile_loadd(5, q + 16 * DIM * 2 + d * 64, DIM * 2);
    _tile_loadd(6, pack[0][d], 64);
    _tile_loadd(7, pack[1][d], 64);
    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
  }
  _tile_stored(0, res[0], 128); _tile_stored(1, res[0] + 16, 128);
  _tile_stored(2, res[16], 128); _tile_stored(3, res[16] + 16, 128);
  for (long t = 0; t < tokens; t++) {
    __m512 a = zero, b = zero;
    for (int h = 0; h < HEADS; h++) {
      a = _mm512_add_ps(a, _mm512_max_ps(_mm512_load_ps(res[t * HEADS + h]), zero));
      b = _mm512_add_ps(b, _mm512_max_ps(_mm512_load_ps(res[t * HEADS + h] + 16), zero));
    }
    _mm512_mask_storeu_ps(out[t] + column, m0, _mm512_mul_ps(a, factor));
    _mm512_mask_storeu_ps(out[t] + column + 16, m1, _mm512_mul_ps(b, factor));
  }
}

// out[row][key] = scale * sum over the 4 queries of max(0, query * key), for the keys that row can see (more may be written).
//   queries   [rows][q_stride] BF16, the 4 queries of a token one after the other
//   cache     the keys in pages of page_keys keys, page_stride numbers apart; pages[request][i] is the page of keys i * page_keys...
//   row_req   the request of each row
//   visible   how many keys each row can see, at most columns; row_req, visible and pages as in vLLM's paged_mqa_logits_cpu
// Every page is loaded once for all rows that can see it, also when they belong to requests that share the page.
// page_keys must be a multiple of 32. Returns 0, or -1 if there is no memory or no permission to use AMX.
int scan_index(const uint16_t *queries, long q_stride, long rows, const uint16_t *cache, long page_stride, long num_pages, const int64_t *pages, long num_reqs,
               long pages_per_req, long page_keys, const int32_t *row_req, const int64_t *visible, long columns, float scale, float *out) {
  if (page_keys % KEYS || syscall(SYS_arch_prctl, 0x1023, 18)) return -1;
  int failed = 0;
#pragma omp parallel reduction(+ : failed)
  {
    // for the current page: rows in groups of up to 8 that see the same physical page; head[p] is the first group of page p
    int32_t *head = malloc((num_pages + 1) * sizeof(int32_t)), *next = malloc((2 * rows + 2) * sizeof(int32_t)), *count = next + rows + 1;
    int64_t *phys = malloc((rows + 1) * sizeof(int64_t)), *member = malloc((rows * GROUP + 1) * sizeof(int64_t));
    if (!head || !next || !phys || !member) failed = 1;
    else {
      memset(head, 0xff, (num_pages + 1) * sizeof(int32_t));
      struct tilecfg c;
      memset(&c, 0, sizeof c);
      c.palette = 1;
      for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
      _tile_loadconfig(&c);
      char pack[2][4][1024] __attribute__((aligned(64)));
      uint16_t some[GROUP * HEADS * DIM] __attribute__((aligned(64)));
      const __m512 factor = _mm512_set1_ps(scale), none = _mm512_set1_ps(-__builtin_inff());
      long current = -1, groups = 0;
#pragma omp for schedule(static)
      for (long tile = 0; tile < (columns + KEYS - 1) / KEYS; tile++) {
        long k = tile * KEYS, page = k / page_keys, width = columns - k < KEYS ? columns - k : KEYS;
        __mmask16 m0 = width >= 16 ? 0xffff : (1 << width) - 1, m1 = width >= 32 ? 0xffff : width > 16 ? (1 << (width - 16)) - 1 : 0;
        if (page != current) {
          for (long g = 0; g < groups; g++) head[phys[g]] = -1;
          groups = 0;
          current = page;
          for (long r = 0; r < rows; r++) {
            if (visible[r] <= page * page_keys) continue;
            long q = row_req[r], p = q >= 0 && q < num_reqs && page < pages_per_req ? pages[q * pages_per_req + page] : -1;
            if (p < 0 || p >= num_pages) p = num_pages;  // no such page
            long g = head[p];
            if (g < 0 || count[g] == GROUP) {  // the newest group of a page comes first
              next[groups] = g;
              g = head[p] = groups++;
              phys[g] = p;
              count[g] = 0;
            }
            member[g * GROUP + count[g]++] = r;
          }
        }
        long packed = -1;
        for (long g = 0; g < groups; g++) {
          const int64_t *m = member + g * GROUP;
          float *to[GROUP];
          for (long t = 0; t < count[g]; t++) to[t] = out + m[t] * columns;
          if (phys[g] == num_pages) {
            for (long t = 0; t < count[g]; t++) { _mm512_mask_storeu_ps(to[t] + k, m0, none); _mm512_mask_storeu_ps(to[t] + k + 16, m1, none); }
            continue;
          }
          if (packed != phys[g]) {
            const char *keys = (const char *)(cache + phys[g] * page_stride + k % page_keys * DIM);
            for (int s = 0; s < 2; s++)
              for (int d = 0; d < 4; d++) transpose16(keys + s * 16 * DIM * 2 + d * 64, DIM * 2, pack[s][d]);
            packed = phys[g];
          }
          const char *q = (const char *)(queries + m[0] * q_stride);
          if (count[g] < GROUP || q_stride != HEADS * DIM || m[GROUP - 1] - m[0] != GROUP - 1) {  // not one piece of memory: copy
            for (long t = 0; t < count[g]; t++) memcpy(some + t * HEADS * DIM, queries + m[t] * q_stride, HEADS * DIM * 2);
            memset(some + count[g] * HEADS * DIM, 0, (GROUP - count[g]) * HEADS * DIM * 2);
            q = (const char *)some;
          }
          compare(q, pack, to, count[g], k, m0, m1, factor);
        }
      }
      _tile_release();
    }
    free(head); free(next); free(phys); free(member);
  }
  return failed ? -1 : 0;
}

struct item { float score; int32_t index; };

static inline int better(struct item a, struct item b) { return a.score > b.score || (a.score == b.score && a.index < b.index); }

// Keep the BEST best of n > BEST items, in any order, and return the worst of them (quickselect)
static float shrink(struct item *v, long n) {
  long lo = 0, hi = n - 1;
  while (lo < hi) {
    struct item a = v[lo], b = v[(lo + hi) / 2], c = v[hi], pivot = better(a, b) ? (better(b, c) ? b : better(a, c) ? c : a) : (better(a, c) ? a : better(b, c) ? c : b);
    long i = lo, j = hi;
    while (i <= j) {
      while (better(v[i], pivot)) i++;
      while (better(pivot, v[j])) j--;
      if (i <= j) { struct item t = v[i]; v[i++] = v[j]; v[j--] = t; }
    }
    if (BEST - 1 <= j) hi = j;
    else if (BEST - 1 >= i) lo = i;
    else break;
  }
  float worst = v[0].score;
  for (long i = 1; i < BEST; i++) if (v[i].score < worst) worst = v[i].score;
  return worst;
}

static int by_index(const void *a, const void *b) { return *(const int32_t *)a - *(const int32_t *)b; }

// best[row] = the positions of the 512 highest scores of each row, in order, -1 if there are fewer; the first one wins a tie.
// The same as vLLM's topk_transform_512_cpu in the way the model calls it. Only finite scores count.
void best_512(const float *scores, long rows, long columns, const int64_t *visible, int32_t *best) {
#pragma omp parallel
  {
    struct item v[4 * BEST + 16];
    float some[16] __attribute__((aligned(64)));
    int32_t where[16] __attribute__((aligned(64)));
    const __m512i steps = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma omp for schedule(static)
    for (long r = 0; r < rows; r++) {
      const float *s = scores + r * columns;
      long n = visible[r] < columns ? visible[r] : columns, have = 0;
      __m512 limit = _mm512_set1_ps(-__builtin_inff()), most = _mm512_set1_ps(__builtin_inff());
      for (long i = 0; i < n; i += 16) {  // a later item with the same score as the worst never gets in, so "greater" is enough
        __mmask16 m = n - i >= 16 ? 0xffff : (1 << (n - i)) - 1;
        __m512 x = _mm512_maskz_loadu_ps(m, s + i);
        m = _mm512_mask_cmp_ps_mask(m, x, limit, _CMP_GT_OQ) & _mm512_cmp_ps_mask(x, most, _CMP_LT_OQ);
        if (!m) continue;
        int c = __builtin_popcount(m);
        _mm512_store_ps(some, _mm512_maskz_compress_ps(m, x));
        _mm512_store_si512(where, _mm512_maskz_compress_epi32(m, _mm512_add_epi32(_mm512_set1_epi32(i), steps)));
        for (int j = 0; j < c; j++) v[have + j] = (struct item){some[j], where[j]};
        have += c;
        if (have >= 4 * BEST) { limit = _mm512_set1_ps(shrink(v, have)); have = BEST; }
      }
      if (have > BEST) { shrink(v, have); have = BEST; }
      int32_t *b = best + r * BEST;
      for (long j = 0; j < have; j++) b[j] = v[j].index;
      qsort(b, have, sizeof *b, by_index);
      for (long j = have; j < BEST; j++) b[j] = -1;
    }
  }
}
