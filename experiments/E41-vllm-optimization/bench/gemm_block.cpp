// How fast is one AMX core on the shapes of Qwen4's routed experts, and does the layout of the input rows matter?
// Uses the same kernel as vLLM: at::native::cpublas::brgemm (oneDNN inside PyTorch), blocks of 32 x 32.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <immintrin.h>
using at::BFloat16;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class T> T* big(size_t n) {
  void* p = mmap(0, n * sizeof(T) + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  p = (void*)(((uintptr_t)p + (2 << 20) - 1) & ~(uintptr_t)((2 << 20) - 1));
  madvise(p, n * sizeof(T), MADV_HUGEPAGE);
  return (T*)p;
}
static void brg(int M, int N, int K, int lda, bool add, const BFloat16* A, const BFloat16* B, float* C) {
  at::native::cpublas::brgemm(M, N, K, lda, N, N, add, A, B, C);
}
int main() {
  at::set_num_threads(1);
  std::mt19937 g(1);
  auto fill = [&](BFloat16* p, size_t n) { for (size_t i = 0; i < n; ++i) p[i] = BFloat16(((int)(g() % 2001) - 1000) * 1e-4f); };
  const int M = 32, N = 32;
  BFloat16 *A = big<BFloat16>(1 << 22), *B = big<BFloat16>(1 << 22);
  fill(A, 1 << 22); fill(B, 1 << 22);
  alignas(64) static float C[32 * 32];
  auto rate = [&](const char* name, double flop, auto&& f) {
    double best = 1e9; int n = 1;
    for (int warm = 0; warm < 2; ++warm) f();
    double t = now(); f(); t = now() - t; n = std::max(1, (int)(0.05 / t));
    for (int r = 0; r < 7; ++r) { double s = now(); for (int i = 0; i < n; ++i) f(); best = std::min(best, (now() - s) / n); }
    printf("%-78s %7.1f GFLOPS\n", name, flop / best / 1e9); fflush(stdout);
  };
  puts("-- one 32 x 32 result block, everything in the caches");
  for (int K : {64, 128, 256, 512, 1024, 2048}) {
    char s[128];
    snprintf(s, 128, "K=%4d, rows packed (row step %d bytes), same blocks again and again", K, K * 2);
    rate(s, 2.0 * M * N * K, [&] { brg(M, N, K, K, false, A, B, C); });
  }
  rate("K=2048 cut into 8 x 256, input repacked per cut (64 x 512 B rows), accumulating", 2.0 * M * N * 2048, [&] {
    for (int k = 0; k < 8; ++k) brg(M, N, 256, 256, k > 0, A + k * M * 256, B + k * N * 256, C); });
  rate("K=2048 cut into 4 x 512, input repacked per cut, accumulating", 2.0 * M * N * 2048, [&] {
    for (int k = 0; k < 4; ++k) brg(M, N, 512, 512, k > 0, A + k * M * 512, B + k * N * 512, C); });
  rate("K=2048 cut into 8 x 256, input not repacked (row step 4096 bytes)", 2.0 * M * N * 2048, [&] {
    for (int k = 0; k < 8; ++k) brg(M, N, 256, 2048, k > 0, A + k * 256, B + k * N * 256, C); });
  rate("K=2048 in one go, row step 4096 + 64 bytes", 2.0 * M * N * 2048, [&] { brg(M, N, 2048, 2048 + 32, false, A, B, C); });

  puts("-- one expert: gate and up, N = 1024 columns, K = 2048, weights already BF16 and in the L2 buffer of 4 blocks");
  // rows of the expert are scattered over the 64 MB activation tensor of a 16,384-token step
  const int H = 2048, T = 16384;
  BFloat16* X = big<BFloat16>((size_t)T * H); fill(X, (size_t)T * H);
  float* out = big<float>(512 * 1024);
  for (int rows : {32, 64, 128, 512}) {
    std::vector<int> id(rows);
    const int MB = rows / 32, NB = 32;
    std::vector<BFloat16> abuf((size_t)rows * H + 64);
    BFloat16* Ab = big<BFloat16>((size_t)std::max(rows, 32) * H);
    double flop = 2.0 * rows * 1024 * H;
    auto pick = [&] { for (auto& i : id) i = g() % T; };
    auto gather = [&](int m0, int n, BFloat16* dst) { for (int r = 0; r < n; ++r) memcpy(dst + (size_t)r * H, X + (size_t)id[m0 + r] * H, H * 2); };
    char s[160];
    snprintf(s, 160, "%3d rows: vLLM's order, input gathered again for each 4 weight blocks", rows);
    rate(s, flop, [&] { pick();
      for (int nbb = 0; nbb < NB; nbb += 4) for (int mb = 0; mb < MB; ++mb) {
        gather(mb * 32, 32, Ab);
        for (int nb = 0; nb < 4; ++nb) brg(32, 32, H, H, false, Ab, B + (size_t)nb * 32 * H, C);
      } });
    snprintf(s, 160, "%3d rows: input gathered once", rows);
    rate(s, flop, [&] { pick(); gather(0, rows, Ab);
      for (int nbb = 0; nbb < NB; nbb += 4) for (int mb = 0; mb < MB; ++mb)
        for (int nb = 0; nb < 4; ++nb) brg(32, 32, H, H, false, Ab + (size_t)mb * 32 * H, B + (size_t)nb * 32 * H, C); });
    snprintf(s, 160, "%3d rows: gathered once into 256-wide panels, K cut into 8", rows);
    static float acc[4][32 * 32];
    rate(s, flop, [&] { pick();
      for (int r = 0; r < rows; ++r) { const BFloat16* src = X + (size_t)id[r] * H; const int mb = r / 32, m = r % 32;
        for (int k = 0; k < 8; ++k) memcpy(Ab + (size_t)mb * 32 * H + k * 32 * 256 + m * 256, src + k * 256, 512); }
      for (int nbb = 0; nbb < NB; nbb += 4) for (int mb = 0; mb < MB; ++mb)
        for (int k = 0; k < 8; ++k) for (int nb = 0; nb < 4; ++nb)
          brg(32, 32, 256, 256, k > 0, Ab + (size_t)mb * 32 * H + k * 32 * 256, B + (size_t)nb * 32 * H + k * 32 * 256, acc[nb]); });
  }
  at::native::cpublas::brgemm_release();
}
