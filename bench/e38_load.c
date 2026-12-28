// One kind of work for a few seconds on some CPUs, to see how fast this host is. Prints one number. e38_host.py runs it.
//   gcc -O3 -march=sapphirerapids -fopenmp -o e38_load e38_load.c && ./e38_load KIND SECONDS CPU,CPU,...
//
//   clock    integer multiplications that wait for each other, one per 3 clock cycles: the clock of light work, in GHz (mean of the CPUs)
//   avx512   GFLOPS of BF16 multiplications in registers
//   amx      TFLOPS of BF16 tile multiplications on data in the L1 and L2 caches
//   memory   GB/s read from 2 GiB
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

struct tilecfg { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed));

int main(int argc, char **argv) {
  if (argc != 4) { fprintf(stderr, "e38_load KIND SECONDS CPUS\n"); return 2; }
  const char *kind = argv[1];
  double seconds = atof(argv[2]), sum = 0;
  int cpus[256], n = 0;
  for (char *t = strtok(argv[3], ","); t && n < 256; t = strtok(NULL, ",")) cpus[n++] = atoi(t);
  size_t bytes = 2UL << 30;
  char *mem = NULL;
  if (!strcmp(kind, "memory")) {
    mem = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return 1;
    madvise(mem, bytes, MADV_HUGEPAGE);
  }
  if (syscall(SYS_arch_prctl, 0x1023, 18) && !strcmp(kind, "amx")) { fprintf(stderr, "no permission to use AMX\n"); return 1; }
#pragma omp parallel num_threads(n) reduction(+ : sum)
  {
    int id = omp_get_thread_num();
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpus[id], &s);
    sched_setaffinity(0, sizeof s, &s);
    char *data = aligned_alloc(4096, 1 << 17), *part = mem ? mem + bytes / n * id : NULL;
    for (int i = 0; i < 1 << 16; i++) ((uint16_t *)data)[i] = 0x3a00 | (i & 0x7f);
    if (part) memset(part, 1, bytes / n);
    if (!strcmp(kind, "amx")) {
      struct tilecfg c;
      memset(&c, 0, sizeof c);
      c.palette = 1;
      for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
      _tile_loadconfig(&c);
    }
#pragma omp barrier
    double start = omp_get_wtime(), now = start, work = 0;
    while (now - start < seconds) {
      if (!strcmp(kind, "clock")) {
        uint64_t x = id + 3, k = 5000000;
        __asm__ volatile("1:\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\timul %0,%0\n\tdec %1\n\tjnz 1b" : "+r"(x), "+r"(k));
        work += 5e6 * 4 * 3;
      } else if (!strcmp(kind, "avx512")) {
        __m512 a[12];
        __m512bh u = (__m512bh)_mm512_load_si512(data), v = (__m512bh)_mm512_load_si512(data + 64);
        for (int i = 0; i < 12; i++) a[i] = _mm512_setzero_ps();
        for (int r = 0; r < 1000000; r++)
          for (int i = 0; i < 12; i++) { a[i] = _mm512_dpbf16_ps(a[i], u, v); __asm__ volatile("" : "+x"(a[i])); }
        work += 1e6 * 12 * 64;
      } else if (!strcmp(kind, "amx")) {
        for (int r = 0; r < 2000; r++) {  // 32 x 32 results from 16 pairs of tiles
          _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
          for (int d = 0; d < 16; d++) {
            _tile_loadd(4, data + d * 2048, 64); _tile_loadd(5, data + d * 2048 + 1024, 64);
            _tile_loadd(6, data + 65536 + d * 2048, 64); _tile_loadd(7, data + 65536 + d * 2048 + 1024, 64);
            _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
          }
          _tile_stored(0, data, 64);
          for (int i = 0; i < 512; i++) ((uint16_t *)data)[i] = 0x3a00 | (i & 0x7f);
        }
        work += 2000.0 * 16 * 4 * 16 * 16 * 64;
      } else if (part) {
        __m512i x = _mm512_setzero_si512(), y = x;
        for (size_t i = 0; i < bytes / n; i += 128) {
          x = _mm512_add_epi64(x, _mm512_load_si512(part + i));
          y = _mm512_add_epi64(y, _mm512_load_si512(part + i + 64));
        }
        __asm__ volatile("" : : "x"(x), "x"(y));
        work += bytes / n;
      } else break;
      now = omp_get_wtime();
    }
    sum += work / (now - start);
    if (!strcmp(kind, "amx")) _tile_release();
    free(data);
  }
  printf("%.4g\n", !strcmp(kind, "clock") ? sum / n / 1e9 : !strcmp(kind, "amx") ? sum / 1e12 : sum / 1e9);
  return 0;
}
