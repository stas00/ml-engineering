// Locality domains: common kernels, stock vs split across the two dies of a B200/B300.
//  gemm:  bf16 cuBLAS C[M,N] = A[M,K] W[K,N], M = 32768 tokens, Llama-3.1-8B linear shapes; split = W and C by output
//         column, half on each die, A on both dies (its copy timed separately)
//  gemv:  bf16 decode matrix-vector product over 8 GiB of weights (K = 4096), batch 1; split = rows by die
//  adamw: fp32 fused AdamW update over 512Mi parameters (p, g, m, v); split = halves by die
// placements: stock (cudaMalloc, all SMs), split (each die's half on its own memory and SMs), split_striped (the same
// 2x70 SMs on cudaMalloc memory), split_copy (gemm only: split with A copied to die 1 in every call), stock_140 (one
// green context of 140 SMs, no locality constraint, on cudaMalloc memory).
// Each case: 5 warmup + 20 timed calls (median, printed as TFLOPS or GBps), then calls back to back for 3 s (printed as
// TFLOPS_3s or GBps_3s, with the window as "POWER_WINDOW <case> <start> <end> <calls>" in Unix time). The 20 timed GEMM
// calls take 15-50 ms, too short for the power cap to settle: judge GEMMs by TFLOPS_3s. Sample power alongside:
//   nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm --format=csv,noheader -lms 100 > smi.csv
// Needs CUDA 13.4+ (cuBLAS from the same toolkit) and a GPU with 2 locality domains; compat libs as for locality-bench.cu.
// SUPPLEMENTAL_SMS=1: as in locality-bench.cu.
// Build: nvcc -O3 -arch=sm_103 -o locality-kernels-bench locality-kernels-bench.cu -lcublas -lcublasLt   (sm_100 for B200)
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <functional>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t ck_err_ = (x); if (ck_err_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(ck_err_)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t cb_st_ = (x); if (cb_st_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d %s: cublas %d\n", __FILE__, __LINE__, #x, (int)cb_st_); exit(1); } } while (0)

static const size_t GiB = 1ull << 30;
static const int WARMUP = 5, REPS = 20;
static const double POWER_WINDOW_S = 3.0;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

struct Exec { cudaStream_t s; int sms; cublasHandle_t h; void *ws; };
int dev = 0, D = 0;
std::vector<cudaMemPool_t> pools;
const size_t WS = 64ull << 20;

void *alloc(int domain, size_t bytes, cudaStream_t s) {  // domain -1 = cudaMalloc
    void *p = nullptr;
    if (domain < 0) CK(cudaMalloc(&p, bytes));
    else { CK(cudaMallocFromPoolAsync(&p, bytes, pools[domain], s)); CK(cudaStreamSynchronize(s)); }
    cudaPointerAttributes a = {}; CK(cudaPointerGetAttributes(&a, p));
    if (a.localityDomainOrdinal != domain) { fprintf(stderr, "domain %d, wanted %d\n", a.localityDomainOrdinal, domain); exit(1); }
    return p;
}
void release(int domain, void *p, cudaStream_t s) {
    if (domain < 0) CK(cudaFree(p)); else { CK(cudaFreeAsync(p, s)); CK(cudaStreamSynchronize(s)); }
}

__global__ void k_fill_bf16(__nv_bfloat16 *p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned x = (unsigned)(i * 2654435761u) ^ seed; x ^= x >> 13; x *= 0x5bd1e995; x ^= x >> 15;
        p[i] = __float2bfloat16(((x & 0xffff) / 65536.f - 0.5f) * 0.1f);
    }
}
__global__ void k_fill_f32(float *p, size_t n, float v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = v;
}
// one warp per row, 4 16-byte loads in flight per lane (K must be a multiple of 1024); x read through the cache
__global__ void k_gemv(const __nv_bfloat16 *__restrict__ W, const __nv_bfloat16 *__restrict__ x, float *y, size_t rows, int K) {
    int lane = threadIdx.x & 31;
    size_t warp = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5, nwarps = ((size_t)gridDim.x * blockDim.x) >> 5;
    for (size_t r = warp; r < rows; r += nwarps) {
        const uint4 *w = reinterpret_cast<const uint4 *>(W + r * K);
        const uint4 *xv = reinterpret_cast<const uint4 *>(x);
        float acc = 0.f;
        for (int c = lane; c < K / 8; c += 128) {
            uint4 a[4], b[4];
#pragma unroll
            for (int u = 0; u < 4; u++) { a[u] = w[c + 32 * u]; b[u] = __ldg(xv + c + 32 * u); }
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const __nv_bfloat162 *a2 = reinterpret_cast<const __nv_bfloat162 *>(&a[u]), *b2 = reinterpret_cast<const __nv_bfloat162 *>(&b[u]);
                for (int j = 0; j < 4; j++) { float2 fa = __bfloat1622float2(a2[j]), fb = __bfloat1622float2(b2[j]);
                    acc += fa.x * fb.x + fa.y * fb.y; }
            }
        }
        for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, o);
        if (lane == 0) y[r] = acc;
    }
}
// 16-byte loads and stores of p, g, m, v (n must be a multiple of 4)
__global__ void k_adamw(float *__restrict__ p, const float *__restrict__ g, float *__restrict__ m, float *__restrict__ v,
                        size_t n, float lr, float b1, float b2, float eps, float wd, float c1, float c2) {
    float4 *P = (float4 *)p, *Mv = (float4 *)m, *V = (float4 *)v; const float4 *G = (const float4 *)g;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) {
        float4 gi = G[i], mi = Mv[i], vi = V[i], pi = P[i];
        float *gf = &gi.x, *mf = &mi.x, *vf = &vi.x, *pf = &pi.x;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            mf[j] = b1 * mf[j] + (1 - b1) * gf[j]; vf[j] = b2 * vf[j] + (1 - b2) * gf[j] * gf[j];
            pf[j] -= lr * ((mf[j] / c1) / (sqrtf(vf[j] / c2) + eps) + wd * pf[j]);
        }
        Mv[i] = mi; V[i] = vi; P[i] = pi;
    }
}

double timeit(const std::function<void()> &fn) {
    for (int i = 0; i < WARMUP; i++) fn();
    std::vector<double> t;
    for (int i = 0; i < REPS; i++) { double t0 = now(); fn(); t.push_back(now() - t0); }
    return median(t);
}
double power_window(const std::string &tag, const std::function<void()> &fn) {  // -> calls per second
    double w0 = wall(), t0 = now(); int n = 0;
    while (now() - t0 < POWER_WINDOW_S) { fn(); n++; }
    double t1 = now();
    printf("POWER_WINDOW %s %.3f %.3f %d\n", tag.c_str(), w0, wall(), n); fflush(stdout);
    return n / (t1 - t0);
}
void sync_all(const std::vector<Exec *> &ex) { for (auto *e : ex) CK(cudaStreamSynchronize(e->s)); }

// placement p: 0 stock, 1 split, 2 split_striped, 3 split_copy (split, A copied to die 1 inside every call),
// 4 stock_140 (one green context of 140 SMs, cudaMalloc memory) -> (exec, memory domain) per part
const char *PNAME[] = {"stock", "split", "split_striped", "split_copy", "stock_140"};

int main() {
    CK(cudaSetDevice(dev));
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&D, cudaDevAttrLocalityDomainCount, dev));
    printf("INFO sms=%d domains=%d\n", sms, D);
    if (D < 2) { printf("INFO fewer than 2 locality domains, nothing to compare\n"); return 0; }
    int ver = 0;
    Exec ALL; CK(cudaStreamCreateWithFlags(&ALL.s, cudaStreamNonBlocking)); ALL.sms = sms;
    std::vector<Exec> die(D); Exec C140;
    {
        cudaDevResource smr = {}; CK(cudaDeviceGetDevResource(dev, &smr, cudaDevResourceTypeSm));
        std::vector<cudaDevSmResourceGroupParams> prm(D);
        for (int i = 0; i < D; i++) { memset(&prm[i], 0, sizeof(prm[i]));
            prm[i].flags = cudaDevSmResourceGroupLocalityDomainId; prm[i].localityDomainId = i;
#if CUDART_VERSION >= 13050
            if (getenv("SUPPLEMENTAL_SMS")) prm[i].flags |= cudaDevSmResourceGroupLocalityDomainSupplementalSms;
#endif
        }
        std::vector<cudaDevResource> res(D); cudaDevResource rem = {};
        CK(cudaDevSmResourceSplit(res.data(), D, &smr, &rem, 0, prm.data()));
        for (int i = 0; i < D; i++) {
            cudaDevResourceDesc_t desc = nullptr; CK(cudaDevResourceGenerateDesc(&desc, &res[i], 1));
            cudaExecutionContext_t gc; CK(cudaGreenCtxCreate(&gc, desc, dev, 0));
            CK(cudaExecutionCtxStreamCreate(&die[i].s, gc, cudaStreamNonBlocking, 0)); die[i].sms = res[i].sm.smCount;
            printf("INFO die %d: %u SMs\n", i, res[i].sm.smCount);
        }
        {  // as many SMs as the two dies' groups together, no locality constraint
            int want = 0; for (int i = 0; i < D; i++) want += res[i].sm.smCount;
            cudaDevResource all = {}; CK(cudaDeviceGetDevResource(dev, &all, cudaDevResourceTypeSm));
            cudaDevSmResourceGroupParams p1; memset(&p1, 0, sizeof(p1)); p1.smCount = want; p1.coscheduledSmCount = 2;
            cudaDevResource r1 = {}, rem1 = {};
            CK(cudaDevSmResourceSplit(&r1, 1, &all, &rem1, 0, &p1));
            cudaDevResourceDesc_t desc = nullptr; CK(cudaDevResourceGenerateDesc(&desc, &r1, 1));
            cudaExecutionContext_t gc; CK(cudaGreenCtxCreate(&gc, desc, dev, 0));
            CK(cudaExecutionCtxStreamCreate(&C140.s, gc, cudaStreamNonBlocking, 0));
            C140.sms = r1.sm.smCount;
            printf("INFO stock_140 sms=%d\n", C140.sms);
        }
        pools.resize(D);
        for (int i = 0; i < D; i++) {
            cudaMemPoolProps pp = {}; pp.allocType = cudaMemAllocationTypePinned;
            pp.location.type = cudaMemLocationTypeDeviceLocalityDomain;
            pp.location.localized.deviceId = (unsigned char)dev; pp.location.localized.localityDomainId = (unsigned char)i;
            CK(cudaMemPoolCreate(&pools[i], &pp));
            uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pools[i], cudaMemPoolAttrReleaseThreshold, &thr));
        }
    }
    for (Exec *e : {&ALL, &die[0], &die[1], &C140}) {
        CB(cublasCreate(&e->h)); CB(cublasSetStream(e->h, e->s));
        CK(cudaMalloc(&e->ws, WS)); CB(cublasSetWorkspace(e->h, e->ws, WS));
        CB(cublasSetMathMode(e->h, CUBLAS_DEFAULT_MATH));
    }
    CB(cublasGetVersion(ALL.h, &ver)); printf("INFO cublas %d\n", ver);
    auto parts = [&](int p) -> std::vector<std::pair<Exec *, int>> {
        if (p == 0) return {{&ALL, -1}};
        if (p == 1 || p == 3) return {{&die[0], 0}, {&die[1], 1}};
        if (p == 4) return {{&C140, -1}};
        return {{&die[0], -1}, {&die[1], -1}};
    };

    // ---- GEMM
    struct Shape { const char *name; int K, N; };
    const int M = 32768;
    std::vector<Shape> shapes = {{"qkv", 4096, 6144}, {"o", 4096, 4096}, {"up", 4096, 14336}, {"down", 14336, 4096}};
    for (auto &sh : shapes) {
        for (int p = 0; p < 5; p++) {
            auto pr = parts(p); int np = pr.size(); int n = sh.N / np;
            std::vector<__nv_bfloat16 *> A(np), W(np), C(np);
            for (int i = 0; i < np; i++) {
                Exec *e = pr[i].first; int d = pr[i].second;
                A[i] = (__nv_bfloat16 *)alloc(d, (size_t)M * sh.K * 2, e->s);
                W[i] = (__nv_bfloat16 *)alloc(d, (size_t)sh.K * n * 2, e->s);
                C[i] = (__nv_bfloat16 *)alloc(d, (size_t)M * n * 2, e->s);
                k_fill_bf16<<<1024, 256, 0, e->s>>>(A[i], (size_t)M * sh.K, 1);
                k_fill_bf16<<<1024, 256, 0, e->s>>>(W[i], (size_t)sh.K * n, 2 + i);
            }
            for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s));
            float alpha = 1.f, beta = 0.f;
            auto run = [&] {
                if (p == 3) CK(cudaMemcpyAsync(A[1], A[0], (size_t)M * sh.K * 2, cudaMemcpyDeviceToDevice, die[1].s));
                for (int i = 0; i < np; i++)
                    CB(cublasGemmEx(pr[i].first->h, CUBLAS_OP_N, CUBLAS_OP_N, n, M, sh.K, &alpha, W[i], CUDA_R_16BF, n,
                                    A[i], CUDA_R_16BF, sh.K, &beta, C[i], CUDA_R_16BF, n, CUBLAS_COMPUTE_32F,
                                    CUBLAS_GEMM_DEFAULT));
                for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s));
            };
            double t = timeit(run);
            double tf = 2.0 * M * sh.N * sh.K / t / 1e12;
            printf("RESULT gemm_%s %s TFLOPS %.1f ms %.3f\n", sh.name, PNAME[p], tf, t * 1e3); fflush(stdout);
            if (p == 1) {  // copying A to the second die
                double tc = timeit([&] { CK(cudaMemcpyAsync(A[1], A[0], (size_t)M * sh.K * 2, cudaMemcpyDeviceToDevice, die[1].s));
                                         CK(cudaStreamSynchronize(die[1].s)); });
                printf("RESULT gemm_%s A_copy ms %.3f\n", sh.name, tc * 1e3);
            }
            double cps = power_window(std::string("gemm_") + sh.name + "_" + PNAME[p], run);
            printf("RESULT gemm_%s %s TFLOPS_3s %.1f\n", sh.name, PNAME[p], 2.0 * M * sh.N * sh.K * cps / 1e12);
            for (int i = 0; i < np; i++) { Exec *e = pr[i].first; int d = pr[i].second;
                release(d, A[i], e->s); release(d, W[i], e->s); release(d, C[i], e->s); }
        }
    }

    // ---- GEMV (decode), 8 GiB of bf16 weights, K = 4096
    {
        const int K = 4096; const size_t rows = 8 * GiB / (K * 2);
        for (int p : {0, 1, 2, 4}) {
            auto pr = parts(p); int np = pr.size(); size_t r = rows / np;
            std::vector<__nv_bfloat16 *> W(np), x(np); std::vector<float *> y(np);
            for (int i = 0; i < np; i++) { Exec *e = pr[i].first; int d = pr[i].second;
                W[i] = (__nv_bfloat16 *)alloc(d, r * K * 2, e->s); x[i] = (__nv_bfloat16 *)alloc(d, K * 2, e->s);
                y[i] = (float *)alloc(d, r * 4, e->s);
                k_fill_bf16<<<1024, 256, 0, e->s>>>(W[i], r * K, 7 + i); k_fill_bf16<<<4, 256, 0, e->s>>>(x[i], K, 9); }
            for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s));
            double best = 1e30; int bb = 0;
            for (int bps : {4, 8, 16, 32}) {
                auto run = [&] { for (int i = 0; i < np; i++) k_gemv<<<pr[i].first->sms * bps, 256, 0, pr[i].first->s>>>(W[i], x[i], y[i], r, K);
                                 for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s)); };
                double t = timeit(run); if (t < best) { best = t; bb = bps; }
            }
            printf("RESULT gemv %s GBps %.1f ms %.3f blocks_per_sm %d\n", PNAME[p], rows * K * 2.0 / best / 1e9, best * 1e3, bb);
            double cps = power_window(std::string("gemv_") + PNAME[p], [&] {
                for (int i = 0; i < np; i++) k_gemv<<<pr[i].first->sms * bb, 256, 0, pr[i].first->s>>>(W[i], x[i], y[i], r, K);
                for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s)); });
            printf("RESULT gemv %s GBps_3s %.1f\n", PNAME[p], rows * K * 2.0 * cps / 1e9);
            for (int i = 0; i < np; i++) { Exec *e = pr[i].first; int d = pr[i].second;
                release(d, W[i], e->s); release(d, x[i], e->s); release(d, y[i], e->s); }
        }
    }

    // ---- AdamW, 512Mi fp32 params
    {
        const size_t N = 512ull << 20;
        for (int p : {0, 1, 2, 4}) {
            auto pr = parts(p); int np = pr.size(); size_t n = N / np;
            std::vector<float *> P(np), G(np), Mm(np), V(np);
            for (int i = 0; i < np; i++) { Exec *e = pr[i].first; int d = pr[i].second;
                P[i] = (float *)alloc(d, n * 4, e->s); G[i] = (float *)alloc(d, n * 4, e->s);
                Mm[i] = (float *)alloc(d, n * 4, e->s); V[i] = (float *)alloc(d, n * 4, e->s);
                k_fill_f32<<<1024, 256, 0, e->s>>>(P[i], n, 0.01f); k_fill_f32<<<1024, 256, 0, e->s>>>(G[i], n, 0.001f);
                k_fill_f32<<<1024, 256, 0, e->s>>>(Mm[i], n, 0.f); k_fill_f32<<<1024, 256, 0, e->s>>>(V[i], n, 0.f); }
            for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s));
            double best = 1e30; int bb = 0;
            for (int bps : {4, 8, 16}) {
                auto run = [&] { for (int i = 0; i < np; i++) k_adamw<<<pr[i].first->sms * bps, 256, 0, pr[i].first->s>>>(
                                     P[i], G[i], Mm[i], V[i], n, 1e-5f, 0.9f, 0.95f, 1e-8f, 0.1f, 0.5f, 0.5f);
                                 for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s)); };
                double t = timeit(run); if (t < best) { best = t; bb = bps; }
            }
            printf("RESULT adamw %s GBps %.1f ms %.3f blocks_per_sm %d\n", PNAME[p], N * 28.0 / best / 1e9, best * 1e3, bb);
            double cps = power_window(std::string("adamw_") + PNAME[p], [&] {
                for (int i = 0; i < np; i++) k_adamw<<<pr[i].first->sms * bb, 256, 0, pr[i].first->s>>>(
                    P[i], G[i], Mm[i], V[i], n, 1e-5f, 0.9f, 0.95f, 1e-8f, 0.1f, 0.5f, 0.5f);
                for (auto &q : pr) CK(cudaStreamSynchronize(q.first->s)); });
            printf("RESULT adamw %s GBps_3s %.1f\n", PNAME[p], N * 28.0 * cps / 1e9);
            for (int i = 0; i < np; i++) { Exec *e = pr[i].first; int d = pr[i].second;
                release(d, P[i], e->s); release(d, G[i], e->s); release(d, Mm[i], e->s); release(d, V[i], e->s); }
        }
    }
    printf("INFO done\n");
    return 0;
}
