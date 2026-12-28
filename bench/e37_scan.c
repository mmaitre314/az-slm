// Searching the index of a long context, as a benchmark and as a library that e37_amx.py puts into vLLM.
//   gcc -O3 -march=native -fopenmp -o e37_scan e37_scan.c -lm && ./e37_scan [CPU list, one per thread]    # one JSON line per measurement
//   gcc -O3 -march=native -fopenmp -shared -fPIC -DLIBRARY -o e37_scan.so e37_scan.c
//
// Qwen4's sparse attention layers keep one key of 128 BF16 numbers for every 4 tokens. For each token that is computed, every
// earlier key is compared with 4 queries, and the 512 best keys decide which 2,048 tokens the layer looks at. Ways to do it:
//   vllm    as vLLM's csrc/cpu/sgl-kernels/paged_mqa_logits.cpp: one token after the other, each with all keys
//   blocks  the same instructions, but some keys at a time (they stay in the L2 cache) with all tokens
//   amx     some keys at a time, compared with the queries of 8 tokens at once by AMX tiles (scan_index below)
// The tokens can be neighbours in one text (prefill), the next tokens of many requests with a text each (decode), or the next tokens
// of many requests about the same text. Picking the 512 best is timed as well: as vLLM does it (heap), and with AVX-512 (best_512).
#define _GNU_SOURCE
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

#ifndef LIBRARY
#include <math.h>
#include <sched.h>
#include <stdio.h>
#include <sys/mman.h>

#define LAYERS 10
#define PAGE 160                // keys per page: 640 tokens
#define CHUNK 256               // keys per block: 64 KiB
#define WORKSPACE (128L << 20)  // vLLM searches for as many tokens at once as have room for their scores in 128 MiB
#define MOST 262144             // keys of 1M tokens
#define TOTAL 675000            // keys of all texts together, about as many as fit into a 54 GiB cache
#define SCALE 0.08838835f

struct work { const uint16_t *queries, *keys; long rows, n, texts, per_text; float *out; };  // rows of text r % texts, n keys each

static int cpus[256], ncpus;
static int64_t *pages, seen[4096];
static int32_t req[4096];

static void pin(void) {
  if (!ncpus) return;
  cpu_set_t s;
  CPU_ZERO(&s);
  CPU_SET(cpus[omp_get_thread_num() % ncpus], &s);
  sched_setaffinity(0, sizeof s, &s);
}

static void *huge(size_t bytes) {
  void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) { perror("mmap"); exit(1); }
  madvise(p, bytes, MADV_HUGEPAGE);
  return p;
}

static inline void load(const uint16_t *p, __m512bh v[4]) {
  for (int i = 0; i < 4; i++) v[i] = (__m512bh)_mm512_loadu_si512(p + i * 32);
}

static inline float dot(const __m512bh k[4], const __m512bh q[4]) {
  __m512 a = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[0], q[0]), b = _mm512_dpbf16_ps(_mm512_setzero_ps(), k[1], q[1]);
  a = _mm512_dpbf16_ps(a, k[2], q[2]);
  b = _mm512_dpbf16_ps(b, k[3], q[3]);
  return _mm512_reduce_add_ps(_mm512_add_ps(a, b));
}

static inline void score(const struct work *w, long r, long from, long to) {  // keys [from, to) for one token
  __m512bh q[HEADS][4];
  const int64_t *p = pages + req[r] * w->per_text;
  float *out = w->out + r * w->n;
  for (int h = 0; h < HEADS; h++) load(w->queries + (r * HEADS + h) * DIM, q[h]);
  for (long k = from; k < to; k++) {
    __m512bh v[4];
    load(w->keys + (p[k / PAGE] * PAGE + k % PAGE) * DIM, v);
    float s = 0;
    for (int h = 0; h < HEADS; h++) { float d = dot(v, q[h]); s += d > 0 ? d : 0; }
    out[k] = s * SCALE;
  }
}

static void scan_vllm(const struct work *w) {
  long tiles = (w->n + KEYS - 1) / KEYS;
#pragma omp parallel for schedule(static)
  for (long i = 0; i < w->rows * tiles; i++) {
    long from = i % tiles * KEYS;
    score(w, i / tiles, from, from + KEYS < w->n ? from + KEYS : w->n);
  }
}

static void scan_blocks(const struct work *w) {
#pragma omp parallel for schedule(static)
  for (long from = 0; from < w->n; from += CHUNK)
    for (long r = 0; r < w->rows; r++) score(w, r, from, from + CHUNK < w->n ? from + CHUNK : w->n);
}

static void scan_amx(const struct work *w) {
  if (scan_index(w->queries, HEADS * DIM, w->rows, w->keys, PAGE * DIM, 1 << 16, pages, w->texts, w->per_text, PAGE, req, seen, w->n, SCALE, w->out)) exit(1);
}

static void best_heap(const float *scores, long rows, long columns, const int64_t *visible, int32_t *best) {  // the way vLLM does it
#pragma omp parallel for schedule(static)
  for (long r = 0; r < rows; r++) {
    struct item h[BEST];
    const float *s = scores + r * columns;
    long n = visible[r] < columns ? visible[r] : columns, have = n < BEST ? n : BEST;
    for (long i = 0; i < have; i++) {  // the worst item is on top
      struct item x = {s[i], i};
      long at = i;
      while (at && better(h[(at - 1) / 2], x)) { h[at] = h[(at - 1) / 2]; at = (at - 1) / 2; }
      h[at] = x;
    }
    for (long i = have; i < n; i++) {
      struct item x = {s[i], i};
      if (!better(x, h[0])) continue;
      long at = 0;
      for (long c = 1; c < BEST; c = 2 * at + 1) {
        if (c + 1 < BEST && better(h[c], h[c + 1])) c++;
        if (!better(x, h[c])) break;
        h[at] = h[c];
        at = c;
      }
      h[at] = x;
    }
    for (long j = 0; j < BEST; j++) best[r * BEST + j] = j < have ? h[j].index : -1;
    qsort(best + r * BEST, have, sizeof *best, by_index);
  }
}

static uint16_t bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }

static void fill(uint16_t *p, long n) {  // normal distribution, like normalized keys
#pragma omp parallel
  {
    unsigned short seed[3] = {(unsigned short)omp_get_thread_num(), 37, 1};
    uint16_t pool[8192 + 61];
    for (int i = 0; i < 8192 + 61; i++) pool[i] = bf16((float)(sqrt(-2 * log(1 - erand48(seed))) * cos(6.283185307 * erand48(seed))));
#pragma omp for schedule(static)
    for (long i = 0; i < n; i += 64) memcpy(p + i, pool + (nrand48(seed) & 8127), 128);
  }
}

int main(int argc, char **argv) {
  if (argc > 1) for (char *t = strtok(argv[1], ","); t && ncpus < 256; t = strtok(NULL, ",")) cpus[ncpus++] = atoi(t);
  if (ncpus) omp_set_num_threads(ncpus);
#pragma omp parallel
  pin();
  long count = TOTAL / PAGE + 1, layer = count * PAGE * DIM;
  uint16_t *keys = huge(LAYERS * layer * 2), *queries = huge(4096L * HEADS * DIM * 2);
  float *out = huge(WORKSPACE + 4096), *check = huge(WORKSPACE + 4096);
  int32_t *best = huge(4096L * BEST * 4), *best_check = huge(4096L * BEST * 4);
  int64_t *order = huge(count * 8);
  pages = huge(count * 8);
  for (long i = 0; i < count; i++) order[i] = i;
  for (long i = count - 1; i > 0; i--) { long j = lrand48() % (i + 1), t = order[i]; order[i] = order[j]; order[j] = t; }
  fill(keys, LAYERS * layer);
  fill(queries, 4096L * HEADS * DIM);
  struct { const char *name; void (*f)(const struct work *); } ways[] = {{"vllm", scan_vllm}, {"blocks", scan_blocks}, {"amx", scan_amx}};
  struct { const char *kind; long rows, texts, n; } cases[] = {  // tokens at once, texts, keys per text
      {"prefill", 4096, 1, 4096}, {"prefill", 2048, 1, 16384}, {"prefill", 512, 1, 65536}, {"prefill", 256, 1, 131072}, {"prefill", 128, 1, MOST},
      {"decode", 1, 1, 4096}, {"decode", 1, 1, 65536}, {"decode", 1, 1, MOST}, {"decode", 2, 2, MOST}, {"decode", 10, 10, 65536},
      {"decode", 64, 64, 9920}, {"decode", 256, 256, 1760}, {"same text", 16, 1, MOST}, {"same text", 64, 1, MOST}, {"same text", 64, 1, 65536}};
  for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++) {
    struct work w = {queries, keys, cases[c].rows, cases[c].n, cases[c].texts, (cases[c].n + PAGE - 1) / PAGE, out};
    int own = strcmp(cases[c].kind, "same text") != 0;
    if (!own) w.texts = w.rows;  // many requests whose page tables name the same pages
    int64_t *table = huge(w.texts * w.per_text * 8);
    for (long t = 0; t < w.texts; t++) for (long p = 0; p < w.per_text; p++) table[t * w.per_text + p] = order[(own ? t * w.per_text : 0) + p];
    pages = table;
    for (long r = 0; r < w.rows; r++) { req[r] = r % w.texts; seen[r] = w.n - r % 3; }
    if (w.texts == 1) for (long r = 0; r < w.rows; r++) seen[r] = w.n - (w.rows - 1 - r) / 4;  // prefill: each token sees one more
    long repeats = w.rows > 100 && w.texts == 1 ? 2 : 6;
    for (int i = 0; i < 3; i++) {
      if (i == 1 && w.texts > 1) continue;
      double took = 1e9;
      for (int rep = 0; rep < repeats; rep++) {
        double t = omp_get_wtime();
        for (int l = 0; l < LAYERS; l++) { w.keys = keys + l * layer; ways[i].f(&w); }
        t = omp_get_wtime() - t;
        if (t < took) took = t;
      }
      double worst = 0;
      if (!i) memcpy(check, out, w.rows * w.n * 4);
      else for (long r = 0; r < w.rows; r++) for (long k = 0; k < seen[r]; k++) { double e = fabs(out[r * w.n + k] - check[r * w.n + k]); if (e > worst) worst = e; }
      printf("{\"test\": \"scan\", \"kind\": \"%s\", \"way\": \"%s\", \"context\": %ld, \"tokens\": %ld, \"threads\": %d, \"ms\": %.3f, \"ms_per_token\": %.4f, \"keys_gb_s\": %.1f, \"largest_difference\": %.6f}\n",
             cases[c].kind, ways[i].name, w.n * 4, w.rows, omp_get_max_threads(), took * 1e3, took * 1e3 / w.rows, LAYERS * w.rows * w.n * DIM * 2 / took / 1e9, worst);
      fflush(stdout);
    }
    for (int i = 0; i < 2; i++) {
      double took = 1e9;
      for (int rep = 0; rep < 4; rep++) {
        double t = omp_get_wtime();
        for (int l = 0; l < LAYERS; l++) (i ? best_512 : best_heap)(check, w.rows, w.n, seen, i ? best : best_check);
        t = omp_get_wtime() - t;
        if (t < took) took = t;
      }
      printf("{\"test\": \"best512\", \"kind\": \"%s\", \"way\": \"%s\", \"context\": %ld, \"tokens\": %ld, \"threads\": %d, \"ms\": %.3f, \"ms_per_token\": %.4f, \"same\": %s}\n", cases[c].kind,
             i ? "avx512" : "heap", w.n * 4, w.rows, omp_get_max_threads(), took * 1e3, took * 1e3 / w.rows, !i || !memcmp(best, best_check, w.rows * BEST * 4) ? "true" : "false");
      fflush(stdout);
    }
  }
  return 0;
}
#endif
