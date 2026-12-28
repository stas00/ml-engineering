// Locality-domain placement benchmark: latency (pointer chase) and read/write bandwidth for memory on one die (a
// locality domain) or striped across both (cudaMalloc), worked by all SMs or by one die's SMs (a green context).
// Needs CUDA 13.4+ and a GPU with 2 locality domains (B200, B300). On a driver older than R615, put the matching
// cuda-compat libraries first on LD_LIBRARY_PATH; NVIDIA's forward compatibility table lists the driver branches
// each cuda-compat package supports (cuda-compat-13-5: R535, R580, R595, R610, R615, not R570 or R590).
// Build: nvcc -O3 -arch=sm_103 -o locality-bench locality-bench.cu   (sm_100 for B200)
// Run:   ./locality-bench [bandwidth buffer GiB, default 4]
// With SUPPLEMENTAL_SMS=1 (CUDA 13.5+) each die's green context also gets the SMs beyond the guaranteed count; this
// and the other two programs print each die's SM count.
// Each bandwidth case also runs for 3 s and prints "POWER_WINDOW <case> <start> <end> <iterations>" in Unix time;
// to get its power, sample alongside:
//   nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm --format=csv,noheader -lms 100 > smi.csv
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t ck_err_ = (x); if (ck_err_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(ck_err_)); exit(1); } } while (0)

static const size_t GiB = 1ull << 30, MiB = 1ull << 20;
static const int WARMUP = 5, REPS = 20, LINE_U32 = 32;  // 128-byte lines for the chase
static const double POWER_WINDOW_S = 3.0;

// 4 loads in flight per thread: with 1, reads from the other die are limited by latency, not bandwidth
__global__ void k_read(const float4 *__restrict__ p, size_t n, float *out) {
    float4 a = make_float4(0, 0, 0, 0);
    size_t st = (size_t)gridDim.x * blockDim.x, i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (; i + 3 * st < n; i += 4 * st) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; u++) v[u] = p[i + u * st];
#pragma unroll
        for (int u = 0; u < 4; u++) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; }
    }
    for (; i < n; i += st) { float4 v = p[i]; a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
    if (a.x + a.y + a.z + a.w == -1.2345f) *out = a.x;
}
__global__ void k_write(float4 *__restrict__ p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = make_float4((float)i, 1.f, 2.f, 3.f);
}
__global__ void k_link(unsigned *next, const unsigned *perm, size_t lines) {
    for (size_t k = blockIdx.x * (size_t)blockDim.x + threadIdx.x; k < lines; k += (size_t)gridDim.x * blockDim.x)
        next[(size_t)perm[k] * LINE_U32] = perm[(k + 1) % lines];
}
__global__ void k_chase(const unsigned *next, unsigned start, long hops, unsigned *out) {
    unsigned j = start;
    for (long h = 0; h < hops; h++) j = next[(size_t)j * LINE_U32];
    *out = j;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

struct Exec { std::string name; cudaStream_t s; int sms; };
struct Mem { std::string name; int domain; };  // domain -1 = cudaMalloc

int D = 0, dev = 0;
std::vector<cudaMemPool_t> pools;
float *d_sink; unsigned *d_usink;
void *flush_buf; size_t flush_bytes = 1 * GiB;

void *alloc(const Mem &m, size_t bytes, cudaStream_t s) {
    void *p = nullptr;
    if (m.domain < 0) CK(cudaMalloc(&p, bytes));
    else { CK(cudaMallocFromPoolAsync(&p, bytes, pools[m.domain], s)); CK(cudaStreamSynchronize(s)); }
    cudaPointerAttributes a = {}; CK(cudaPointerGetAttributes(&a, p));
    if (a.localityDomainOrdinal != m.domain) { fprintf(stderr, "buffer %s: domain %d, wanted %d\n", m.name.c_str(),
        a.localityDomainOrdinal, m.domain); exit(1); }
    return p;
}
void release(const Mem &m, void *p, cudaStream_t s) {
    if (m.domain < 0) CK(cudaFree(p)); else { CK(cudaFreeAsync(p, s)); CK(cudaStreamSynchronize(s)); }
}

// time `fn` (which enqueues work and syncs): WARMUP untimed, REPS timed, median seconds
template <class F> double timeit(F fn) {
    for (int i = 0; i < WARMUP; i++) fn();
    std::vector<double> t;
    for (int i = 0; i < REPS; i++) { double t0 = now(); fn(); t.push_back(now() - t0); }
    return median(t);
}
template <class F> void power_window(const std::string &tag, F fn) {
    double w0 = wall(), t0 = now(); int n = 0;
    while (now() - t0 < POWER_WINDOW_S) { fn(); n++; }
    printf("POWER_WINDOW %s %.3f %.3f %d\n", tag.c_str(), w0, wall(), n); fflush(stdout);
}

// bandwidth: buffers[i] worked by execs[i] concurrently (1 pair = single placement, 2 pairs = split)
void bandwidth(const std::string &tag, const std::vector<Exec> &ex, const std::vector<float4 *> &buf, size_t per_bytes) {
    size_t n = per_bytes / sizeof(float4);
    for (int op = 0; op < 2; op++) {
        const char *opn = op ? "write" : "read";
        double best = 1e30; int best_bps = 0;
        for (int bps : {2, 4, 8, 16}) {
            auto run = [&] {
                for (size_t i = 0; i < ex.size(); i++) {
                    int g = ex[i].sms * bps;
                    if (op) k_write<<<g, 256, 0, ex[i].s>>>(buf[i], n);
                    else k_read<<<g, 256, 0, ex[i].s>>>(buf[i], n, d_sink);
                }
                for (auto &e : ex) CK(cudaStreamSynchronize(e.s));
            };
            double t = timeit(run);
            if (t < best) { best = t; best_bps = bps; }
        }
        double gbps = per_bytes * ex.size() / best / 1e9;
        printf("RESULT %s %s_GBps %.1f blocks_per_sm %d\n", tag.c_str(), opn, gbps, best_bps); fflush(stdout);
        auto run = [&] {
            for (size_t i = 0; i < ex.size(); i++) {
                int g = ex[i].sms * best_bps;
                if (op) k_write<<<g, 256, 0, ex[i].s>>>(buf[i], n);
                else k_read<<<g, 256, 0, ex[i].s>>>(buf[i], n, d_sink);
            }
            for (auto &e : ex) CK(cudaStreamSynchronize(e.s));
        };
        power_window(tag + "_" + opn, run);
    }
}

void chase_build(unsigned *next, size_t bytes, cudaStream_t s) {
    size_t lines = bytes / (LINE_U32 * 4);
    std::vector<unsigned> perm(lines);
    for (size_t i = 0; i < lines; i++) perm[i] = (unsigned)i;
    std::mt19937_64 rng(1234);
    for (size_t i = lines - 1; i > 0; i--) { std::uniform_int_distribution<size_t> d(0, i - 1); std::swap(perm[i], perm[d(rng)]); }
    unsigned *dp; CK(cudaMalloc(&dp, lines * 4));
    CK(cudaMemcpy(dp, perm.data(), lines * 4, cudaMemcpyHostToDevice));
    k_link<<<1024, 256, 0, s>>>(next, dp, lines); CK(cudaStreamSynchronize(s));
    CK(cudaFree(dp));
}

// latency in ns per hop; cold: L2 flushed before each rep, up to 1Mi hops (every line of a 16 MiB buffer)
void latency(const std::string &tag, const Exec &e, const Mem &m, size_t bytes) {
    unsigned *next = (unsigned *)alloc(m, bytes, e.s);
    chase_build(next, bytes, e.s);
    size_t lines = bytes / (LINE_U32 * 4);
    long cold_hops = (long)std::min<size_t>(lines, 1 << 20), warm_hops = 1 << 20;
    std::vector<double> cold;
    for (int i = 0; i < WARMUP + REPS; i++) {
        CK(cudaMemsetAsync(flush_buf, i & 0xff, flush_bytes, e.s)); CK(cudaStreamSynchronize(e.s));
        double t0 = now(); k_chase<<<1, 1, 0, e.s>>>(next, 0, cold_hops, d_usink); CK(cudaStreamSynchronize(e.s));
        if (i >= WARMUP) cold.push_back(now() - t0);
    }
    printf("RESULT %s_%zuMiB cold_ns %.1f\n", tag.c_str(), bytes / MiB, median(cold) / cold_hops * 1e9);
    k_chase<<<1, 1, 0, e.s>>>(next, 0, (long)std::min<size_t>(lines, warm_hops), d_usink); CK(cudaStreamSynchronize(e.s));
    double t = timeit([&] { k_chase<<<1, 1, 0, e.s>>>(next, 0, warm_hops, d_usink); CK(cudaStreamSynchronize(e.s)); });
    printf("RESULT %s_%zuMiB warm_ns %.1f\n", tag.c_str(), bytes / MiB, t / warm_hops * 1e9); fflush(stdout);
    release(m, next, e.s);
}

int main(int argc, char **argv) {
    size_t bw_bytes = (argc > 1 ? atol(argv[1]) : 4) * GiB;
    CK(cudaSetDevice(dev));
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&D, cudaDevAttrLocalityDomainCount, dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("INFO %s sms=%d domains=%d l2=%d MiB\n", prop.name, sms, D, prop.l2CacheSize / (1 << 20));
    if (D < 2) { printf("INFO fewer than 2 locality domains, nothing to compare\n"); return 0; }

    cudaStream_t all; CK(cudaStreamCreateWithFlags(&all, cudaStreamNonBlocking));
    std::vector<Exec> die;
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
            cudaStream_t s; CK(cudaExecutionCtxStreamCreate(&s, gc, cudaStreamNonBlocking, 0));
            die.push_back({"die" + std::to_string(i), s, (int)res[i].sm.smCount});
            printf("INFO die %d: %u SMs\n", i, res[i].sm.smCount);
        }
        printf("INFO remainder %u SMs\n", rem.sm.smCount);
#if CUDART_VERSION >= 13050
        for (int i = 0; i < D; i++) {  // the die's SMs the default split above leaves in the remainder
            cudaDevSmResourceGroupParams q; memset(&q, 0, sizeof(q));
            q.flags = cudaDevSmResourceGroupLocalityDomainId | cudaDevSmResourceGroupLocalityDomainSupplementalSms;
            q.localityDomainId = i;
            if (cudaDevSmResourceSplit(nullptr, 1, &smr, nullptr, 0, &q) == cudaSuccess)
                printf("INFO die %d with supplemental SMs: %u SMs\n", i, q.smCount);
            else cudaGetLastError();
        }
#endif
        pools.resize(D);
        for (int i = 0; i < D; i++) {
            cudaMemPoolProps pp = {}; pp.allocType = cudaMemAllocationTypePinned;
            pp.location.type = cudaMemLocationTypeDeviceLocalityDomain;
            pp.location.localized.deviceId = (unsigned char)dev; pp.location.localized.localityDomainId = (unsigned char)i;
            CK(cudaMemPoolCreate(&pools[i], &pp));
            uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pools[i], cudaMemPoolAttrReleaseThreshold, &thr));
        }
    }
    Exec ALL{"all", all, sms};
    CK(cudaMalloc(&d_sink, 64)); CK(cudaMalloc(&d_usink, 64)); CK(cudaMalloc(&flush_buf, flush_bytes));
    Mem STRIPED{"striped", -1}, M0{"mem0", 0}, M1{"mem1", 1};

    // placements: (tag, exec, mem); stock, memory only, compute only, matched, mismatched, + die 1 mirror
    struct P { std::string tag; Exec e; Mem m; };
    std::vector<P> ps = {
        {"stock", ALL, STRIPED}, {"mem_only_d0", ALL, M0}, {"compute_only_d0", die[0], STRIPED},
        {"matched_d0", die[0], M0}, {"mismatched_m0_c1", die[1], M0},
        {"matched_d1", die[1], M1}, {"mismatched_m1_c0", die[0], M1},
    };
    for (auto &p : ps) {
        for (size_t lb : {16 * MiB, 4 * GiB}) latency(p.tag, p.e, p.m, lb);
        float4 *b = (float4 *)alloc(p.m, bw_bytes, p.e.s);
        CK(cudaMemsetAsync(b, 0, bw_bytes, p.e.s)); CK(cudaStreamSynchronize(p.e.s));
        bandwidth(p.tag, {p.e}, {b}, bw_bytes);
        release(p.m, b, p.e.s);
    }
    // both dies split: half the bytes on each die, each half worked by its own die
    {
        float4 *b0 = (float4 *)alloc(M0, bw_bytes / 2, die[0].s), *b1 = (float4 *)alloc(M1, bw_bytes / 2, die[1].s);
        CK(cudaMemset(b0, 0, bw_bytes / 2)); CK(cudaMemset(b1, 0, bw_bytes / 2)); CK(cudaDeviceSynchronize());
        bandwidth("split_matched", {die[0], die[1]}, {b0, b1}, bw_bytes / 2);
        bandwidth("split_crossed", {die[1], die[0]}, {b0, b1}, bw_bytes / 2);
        release(M0, b0, die[0].s); release(M1, b1, die[1].s);
    }
    // the same 2x70 SMs on striped memory: separates locality from leaving the remainder SMs idle
    {
        float4 *b = (float4 *)alloc(STRIPED, bw_bytes, all);
        CK(cudaMemset(b, 0, bw_bytes)); CK(cudaDeviceSynchronize());
        bandwidth("split_striped", {die[0], die[1]}, {b, b + bw_bytes / 2 / sizeof(float4)}, bw_bytes / 2);
        release(STRIPED, b, all);
    }
    printf("INFO done\n");
    return 0;
}
