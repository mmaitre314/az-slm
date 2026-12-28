// What the CPU of a VM can do: load data from memory, and multiply with AMX. One JSON line per measurement.
//   gcc -O3 -march=native -fopenmp -o e36_hw e36_hw.c && ./e36_hw [GiB of data, default 4] [CPU list, one per thread]
//
//   read    GB/s when every thread adds up its own part of an array much larger than the caches
//   copy    GB/s when it copies half of the array to the other half; read and written bytes both count, as in STREAM
//   amx     TFLOPS of BF16 tile multiplications on data that stays in the L2 cache (a multiplication and an addition are 2)
//   stream  the same, but the weights come from memory and each block of them is used for `rows` input rows ("tokens")
//           before the next block is loaded. That is what a batch does: more rows per load, more arithmetic per byte
#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define COLS 32          // output columns per weight block: two tiles
#define DEPTH 1024       // input length per block, in BF16 values
#define BLOCK (COLS * DEPTH)  // BF16 weights per block: 64 KiB
#define MAX_ROWS 512

static int cpus[256], ncpus;
static double sink;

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

struct tilecfg { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed));

static void configure(int rows0, int rows1) {  // tiles 0-3: results, 4-5: inputs, 6-7: weights
  struct tilecfg c;
  memset(&c, 0, sizeof c);
  c.palette = 1;
  for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
  c.rows[0] = c.rows[1] = c.rows[4] = rows0;
  c.rows[2] = c.rows[3] = c.rows[5] = rows1;
  _tile_loadconfig(&c);
}

// out[rows][COLS] += in[rows][DEPTH] x one weight block, 32 rows at a time. The last pass requests the next block early
static void multiply(const char *in, const char *w, float *out, int rows, int prefetch) {
  for (int r = 0; r < rows; r += 32) {
    int m = rows - r < 32 ? rows - r : 32, m0 = m < 16 ? m : 16, m1 = m - m0;
    const char *a = in + (size_t)r * DEPTH * 2;
    float *o = out + (size_t)r * COLS;
    configure(m0, m1 ? m1 : 1);
    _tile_loadd(0, o, COLS * 4);
    _tile_loadd(1, o + 16, COLS * 4);
    if (m1) { _tile_loadd(2, o + 16 * COLS, COLS * 4); _tile_loadd(3, o + 16 * COLS + 16, COLS * 4); }
    for (int k = 0; k < DEPTH / 32; k++) {  // 32 inputs per step; weights are stored in pairs
      const char *b = w + (size_t)k * 32 * COLS * 2;
      if (prefetch && r + 32 >= rows)
        for (int l = 0; l < 32 * COLS * 2; l += 64) _mm_prefetch(b + BLOCK * 2 + l, _MM_HINT_T1);
      _tile_loadd(6, b, 128);
      _tile_loadd(7, b + 64, 128);
      _tile_loadd(4, a + k * 64, DEPTH * 2);
      _tile_dpbf16ps(0, 4, 6);
      _tile_dpbf16ps(1, 4, 7);
      if (m1) {
        _tile_loadd(5, a + 16 * (size_t)DEPTH * 2 + k * 64, DEPTH * 2);
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
      }
    }
    _tile_stored(0, o, COLS * 4);
    _tile_stored(1, o + 16, COLS * 4);
    if (m1) { _tile_stored(2, o + 16 * COLS, COLS * 4); _tile_stored(3, o + 16 * COLS + 16, COLS * 4); }
  }
}

int main(int argc, char **argv) {
  size_t gib = argc > 1 ? strtoul(argv[1], NULL, 10) : 4, bytes = gib << 30, blocks = bytes / (BLOCK * 2);
  if (argc > 2) for (char *t = strtok(argv[2], ","); t && ncpus < 256; t = strtok(NULL, ",")) cpus[ncpus++] = atoi(t);
  int all = ncpus ? ncpus : omp_get_max_threads();
  if (syscall(SYS_arch_prctl, 0x1023, 18)) { fprintf(stderr, "no permission to use AMX\n"); return 1; }
  char *mem = huge(bytes);
#pragma omp parallel num_threads(all)
  {
    pin();
#pragma omp for schedule(static)
    for (size_t b = 0; b < blocks; b++) {  // small numbers in BF16: 0x3a00 is about 0.0005
      uint16_t *p = (uint16_t *)(mem + b * BLOCK * 2);
      for (int i = 0; i < BLOCK; i++) p[i] = 0x3a00 | (i & 0x7f);
    }
  }
  int counts[] = {1, 2, 4, all / 2, all}, last = 0;
  for (int c = 0; c < 5; c++) {
    int t = counts[c];
    if (t <= last || t > all) continue;
    last = t;
    double read = 0, copy = 0;
    for (int rep = 0; rep < 4; rep++) {
      double s = omp_get_wtime(), total = 0;
#pragma omp parallel num_threads(t) reduction(+ : total)
      {
        pin();
        size_t n = bytes / 256 / t, from = n * omp_get_thread_num();
        __m512i x0 = _mm512_setzero_si512(), x1 = x0, x2 = x0, x3 = x0;
        for (size_t i = from; i < from + n; i++) {
          const char *p = mem + i * 256;
          x0 = _mm512_add_epi64(x0, _mm512_load_si512(p));
          x1 = _mm512_add_epi64(x1, _mm512_load_si512(p + 64));
          x2 = _mm512_add_epi64(x2, _mm512_load_si512(p + 128));
          x3 = _mm512_add_epi64(x3, _mm512_load_si512(p + 192));
        }
        total += _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_add_epi64(x0, x1), _mm512_add_epi64(x2, x3)));
      }
      double gbs = bytes / (omp_get_wtime() - s) / 1e9;
      sink += total;
      if (gbs > read) read = gbs;
      s = omp_get_wtime();
#pragma omp parallel num_threads(t)
      {
        pin();
        size_t n = bytes / 2 / 64 / t, from = n * omp_get_thread_num();
        for (size_t i = from; i < from + n; i++) _mm512_store_si512(mem + bytes / 2 + i * 64, _mm512_load_si512(mem + i * 64));
      }
      gbs = bytes / (omp_get_wtime() - s) / 1e9;
      if (gbs > copy) copy = gbs;
    }
    printf("{\"test\": \"read\", \"threads\": %d, \"gb_s\": %.1f}\n{\"test\": \"copy\", \"threads\": %d, \"gb_s\": %.1f}\n", t, read, t, copy);
    fflush(stdout);
  }
  // rows 0: the same block again and again (stays in the cache); else a pass over all weights
  int rows_list[] = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
  for (int i = 0; i < 11; i++) {
    int cached = rows_list[i] == 0, rows = cached ? 128 : rows_list[i];
    size_t n = cached ? 4000 : blocks / all;  // blocks per thread
    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
      double s = 0, total = 0;
#pragma omp parallel num_threads(all) reduction(+ : total)
      {
        pin();
        syscall(SYS_arch_prctl, 0x1023, 18);
        char *in = aligned_alloc(64, MAX_ROWS * DEPTH * 2);
        float *out = aligned_alloc(64, MAX_ROWS * COLS * 4);
        for (int j = 0; j < MAX_ROWS * DEPTH; j++) ((uint16_t *)in)[j] = 0x3a00 | (j & 0x3f);
        memset(out, 0, MAX_ROWS * COLS * 4);
        size_t from = n * omp_get_thread_num();
#pragma omp barrier
#pragma omp master
        s = omp_get_wtime();
        for (size_t b = 0; b < n; b++) multiply(in, mem + (cached ? (size_t)omp_get_thread_num() : from + b) * BLOCK * 2, out, rows, !cached);
#pragma omp barrier
#pragma omp master
        s = omp_get_wtime() - s;
        total += out[0];
        _tile_release();
        free(in);
        free(out);
      }
      sink += total;
      if (s < best) best = s;
    }
    double weights = (double)n * all * BLOCK, tflops = 2.0 * rows * weights / best / 1e12;
    if (cached) printf("{\"test\": \"amx\", \"threads\": %d, \"tflops\": %.2f}\n", all, tflops);
    else printf("{\"test\": \"stream\", \"threads\": %d, \"rows\": %d, \"tflops\": %.3f, \"weights_gb_s\": %.1f}\n", all, rows, tflops, weights * 2 / best / 1e9);
    fflush(stdout);
  }
  fprintf(stderr, "checksum %g\n", sink);
  return 0;
}
