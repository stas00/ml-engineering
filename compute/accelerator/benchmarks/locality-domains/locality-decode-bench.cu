// Locality domains: a Llama-3.1-8B decode step (32 layers, hidden 4096, 32 q / 8 kv heads of 128, MLP 14336,
// vocab 128256, bf16 weights, bf16 KV cache of 32Ki tokens per sequence), batch B = 1, 8, 32 sequences per GPU.
// Per layer: RMSNorm, qkv GEMM, attention over the whole KV cache (cuBLAS batched GEMMs + softmax), o GEMM, residual
// add, RMSNorm, gate/up GEMM, SiLU*up, down GEMM, residual add; then RMSNorm and the LM head. Not modelled: embedding
// lookup, RoPE, appending the new token's K/V (all tiny next to the weight and cache reads).
// placements:
//   stock        one model, all 148 SMs, cudaMalloc memory, batch B
//   split        tensor parallel over the two dies: die d holds half the heads (and their KV cache), half the MLP and
//                half the LM head in its own memory and runs on its own 70 SMs; the two partial sums after the o and
//                down projections are added on both dies after a device-side flag sync (2 per layer + 1 at the end)
//   split_striped  as split, on cudaMalloc memory
//   rep_shared   two independent models of batch B/2 each, two streams on the whole GPU, cudaMalloc memory
//   rep_split    two independent models of batch B/2, model d on die d's SMs and memory
//   rep_striped  as rep_split, on cudaMalloc memory
// The flag sync assumes both dies' kernels run at the same time, which their disjoint SMs allow but CUDA doesn't
// guarantee: a wait that lasts 10 s aborts the program instead of hanging.
// Every step is a CUDA graph per model, checked to keep its green context's SMs; if the check fails, or with EAGER=1,
// steps are launched eagerly (INFO graphs=0).
// 3 warmup steps, then 5 trials of 10 back-to-back steps, median ms per step; then steps back to back for 3 s,
// printed as tokps_3s with "POWER_WINDOW <case> <start> <end> <steps>" in Unix time, power sampled as for
// locality-bench.cu. Weights and KV cache are random: only the timing and power mean anything. At batch 32 the two
// replicas need ~170 GB of GPU memory.
// Needs CUDA 13.4+ (cuBLAS from the same toolkit) and a GPU with 2 locality domains; compat libs as for locality-bench.cu.
// SUPPLEMENTAL_SMS=1: as in locality-bench.cu.
// Build: nvcc -O3 -arch=sm_103 -o locality-decode-bench locality-decode-bench.cu -lcublas -lcublasLt   (sm_100 for B200)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <functional>
#include <set>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t ck_err_ = (x); if (ck_err_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(ck_err_)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t cb_st_ = (x); if (cb_st_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d %s: cublas %d\n", __FILE__, __LINE__, #x, (int)cb_st_); exit(1); } } while (0)

typedef __nv_bfloat16 bf16;
static const int NL = 32, HID = 4096, NQ = 32, NKV = 8, HD = 128, INTER = 14336, VOCAB = 128256, CTX = 32768;
static const int WARMUP = 3, TRIALS = 5, STEPS = 10;
static const double POWER_WINDOW_S = 3.0;
static const size_t WS = 64ull << 20;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double wall() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

struct Exec { cudaStream_t s; int sms; cublasHandle_t h; void *ws; };
int dev = 0, D = 0;
std::vector<cudaMemPool_t> pools;

// ---- kernels
__device__ float block_reduce(float v, bool is_max) {
    __shared__ float sh[32];
    for (int o = 16; o; o >>= 1) { float u = __shfl_xor_sync(0xffffffff, v, o); v = is_max ? fmaxf(v, u) : v + u; }
    int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : (is_max ? -INFINITY : 0.f);
    for (int o = 16; o; o >>= 1) { float u = __shfl_xor_sync(0xffffffff, v, o); v = is_max ? fmaxf(v, u) : v + u; }
    return v;
}
__global__ void k_fill(bf16 *p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned x = (unsigned)(i * 2654435761u) ^ seed; x ^= x >> 13; x *= 0x5bd1e995; x ^= x >> 15;
        p[i] = __float2bfloat16(((x & 0xffff) / 65536.f - 0.5f) * 0.1f);
    }
}
__global__ void k_rmsnorm(const bf16 *in, bf16 *out, int n) {
    const bf16 *r = in + (size_t)blockIdx.x * n; bf16 *o = out + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float v = __bfloat162float(r[i]); ss += v * v; }
    float sc = rsqrtf(block_reduce(ss, false) / n + 1e-5f);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = __float2bfloat16(__bfloat162float(r[i]) * sc);
}
__global__ void k_softmax(bf16 *S, int n) {
    bf16 *r = S + (size_t)blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, __bfloat162float(r[i]));
    m = block_reduce(m, true);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(__bfloat162float(r[i]) - m);
    float inv = 1.f / block_reduce(s, false);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] = __float2bfloat16(__expf(__bfloat162float(r[i]) - m) * inv);
}
__global__ void k_silu_mul(const bf16 *gu, bf16 *act, int inter, int B) {
    size_t n = (size_t)B * inter;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        size_t b = i / inter, j = i % inter;
        float g = __bfloat162float(gu[b * 2 * inter + j]), u = __bfloat162float(gu[b * 2 * inter + inter + j]);
        act[i] = __float2bfloat16(g / (1.f + __expf(-g)) * u);
    }
}
__global__ void k_add(bf16 *h, const bf16 *a, const bf16 *b, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(h[i]) + __bfloat162float(a[i]);
        if (b) v += __bfloat162float(b[i]);
        h[i] = __float2bfloat16(v);
    }
}
__global__ void k_step(unsigned *ctr) { (*ctr)++; }
__global__ void k_signal(unsigned *flag, const unsigned *ctr) { __threadfence(); atomicExch(flag, *ctr); }
__global__ void k_wait(unsigned *flag, const unsigned *ctr) {
    unsigned want = *ctr; unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (atomicAdd(flag, 0u) < want) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > 10000000000ull) { printf("k_wait: the other die made no progress in 10 s\n"); __trap(); }
    }
    __threadfence();
}
__global__ void k_smid(int *out) {
    if (threadIdx.x == 0) { int s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); out[blockIdx.x] = s; }
}

// ---- memory
struct Alloc { void *p; int dom; };
void *alloc(std::vector<Alloc> &list, int dom, size_t bytes, cudaStream_t s) {  // dom -1 = cudaMalloc
    void *p = nullptr;
    if (dom < 0) CK(cudaMalloc(&p, bytes));
    else { CK(cudaMallocFromPoolAsync(&p, bytes, pools[dom], s)); CK(cudaStreamSynchronize(s)); }
    cudaPointerAttributes a = {}; CK(cudaPointerGetAttributes(&a, p));
    if (a.localityDomainOrdinal != dom) { fprintf(stderr, "domain %d, wanted %d\n", a.localityDomainOrdinal, dom); exit(1); }
    list.push_back({p, dom});
    return p;
}

// ---- one model or one tensor-parallel half of it
struct Model {
    Exec *e; int dom, B, nq, nkv, inter, vocab, tp_rank;  // tp_rank -1 = whole model
    Model *peer = nullptr;
    std::vector<bf16 *> Wqkv, Wo, Wgu, Wdn, K, V; bf16 *Wlm;
    bf16 *h, *x, *qkv, *S, *attn, *pa, *gu, *act, *pm, *logits;
    std::vector<const void **> sA, sB, oA, oB; std::vector<void **> sC, oC;
    unsigned *flags, *ctr;  // flags[2][2*NL+1], ctr: this model's step counter
    std::vector<Alloc> mem; size_t bytes_read = 0;
    cudaGraphExec_t graph = nullptr;
};

void build(Model &m) {
    cudaStream_t s = m.e->s; int d = m.dom; auto &L = m.mem;
    int nqkv = (m.nq + 2 * m.nkv) * HD;
    auto W = [&](size_t n, unsigned seed) { bf16 *p = (bf16 *)alloc(L, d, n * 2, s); k_fill<<<1024, 256, 0, s>>>(p, n, seed);
                                            m.bytes_read += n * 2; return p; };
    for (int l = 0; l < NL; l++) {
        m.Wqkv.push_back(W((size_t)HID * nqkv, 10 + l)); m.Wo.push_back(W((size_t)m.nq * HD * HID, 50 + l));
        m.Wgu.push_back(W((size_t)HID * 2 * m.inter, 90 + l)); m.Wdn.push_back(W((size_t)m.inter * HID, 130 + l));
        m.K.push_back(W((size_t)m.B * m.nkv * CTX * HD, 170 + l)); m.V.push_back(W((size_t)m.B * m.nkv * CTX * HD, 210 + l));
    }
    m.Wlm = W((size_t)HID * m.vocab, 250);
    auto A = [&](size_t n) { bf16 *p = (bf16 *)alloc(L, d, n * 2, s); k_fill<<<256, 256, 0, s>>>(p, n, 7); return p; };
    m.h = A((size_t)m.B * HID); m.x = A((size_t)m.B * HID); m.qkv = A((size_t)m.B * nqkv);
    m.S = A((size_t)m.B * m.nq * CTX); m.attn = A((size_t)m.B * m.nq * HD); m.pa = A((size_t)m.B * HID);
    m.gu = A((size_t)m.B * 2 * m.inter); m.act = A((size_t)m.B * m.inter); m.pm = A((size_t)m.B * HID);
    m.logits = A((size_t)m.B * m.vocab);
    int nb = m.B * m.nkv;
    for (int l = 0; l < NL; l++) {
        std::vector<const void *> a(nb), b(nb), a2(nb), b2(nb); std::vector<void *> c(nb), c2(nb);
        for (int bb = 0; bb < m.B; bb++) for (int k = 0; k < m.nkv; k++) {
            int i = bb * m.nkv + k;
            a[i] = m.K[l] + (size_t)i * CTX * HD; b[i] = m.qkv + (size_t)bb * nqkv + k * 4 * HD;
            c[i] = m.S + (size_t)i * 4 * CTX;
            a2[i] = m.V[l] + (size_t)i * CTX * HD; b2[i] = c[i]; c2[i] = m.attn + (size_t)bb * m.nq * HD + k * 4 * HD;
        }
        auto up = [&](const std::vector<const void *> &v) { void *p = alloc(L, d, nb * 8, s);
            CK(cudaMemcpy(p, v.data(), nb * 8, cudaMemcpyHostToDevice)); return (const void **)p; };
        auto upc = [&](const std::vector<void *> &v) { void *p = alloc(L, d, nb * 8, s);
            CK(cudaMemcpy(p, v.data(), nb * 8, cudaMemcpyHostToDevice)); return (void **)p; };
        m.sA.push_back(up(a)); m.sB.push_back(up(b)); m.sC.push_back(upc(c));
        m.oA.push_back(up(a2)); m.oB.push_back(up(b2)); m.oC.push_back(upc(c2));
    }
    CK(cudaStreamSynchronize(s));
}
void release(Model &m) {
    for (auto &a : m.mem) { if (a.dom < 0) CK(cudaFree(a.p)); else CK(cudaFreeAsync(a.p, m.e->s)); }
    CK(cudaStreamSynchronize(m.e->s));
    if (m.graph) CK(cudaGraphExecDestroy(m.graph));
}

void gemm(Model &m, const bf16 *X, const bf16 *Wt, bf16 *Y, int K, int N) {  // Y[B,N] = X[B,K] W[K,N], row-major
    float al = 1.f, be = 0.f;
    CB(cublasGemmEx(m.e->h, CUBLAS_OP_N, CUBLAS_OP_N, N, m.B, K, &al, Wt, CUDA_R_16BF, N, X, CUDA_R_16BF, K, &be, Y,
                    CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
void sync_peer(Model &m, int slot) {
    if (m.tp_rank < 0) return;
    k_signal<<<1, 1, 0, m.e->s>>>(m.flags + m.tp_rank * (2 * NL + 1) + slot, m.ctr);
    k_wait<<<1, 1, 0, m.e->s>>>(m.flags + (1 - m.tp_rank) * (2 * NL + 1) + slot, m.ctr);
}
void step(Model &m) {
    cudaStream_t s = m.e->s; int g = m.e->sms * 4; int nqkv = (m.nq + 2 * m.nkv) * HD, nb = m.B * m.nkv;
    float al = 1.f / sqrtf((float)HD), one = 1.f, zero = 0.f;
    k_step<<<1, 1, 0, s>>>(m.ctr);
    for (int l = 0; l < NL; l++) {
        k_rmsnorm<<<m.B, 256, 0, s>>>(m.h, m.x, HID);
        gemm(m, m.x, m.Wqkv[l], m.qkv, HID, nqkv);
        CB(cublasGemmBatchedEx(m.e->h, CUBLAS_OP_T, CUBLAS_OP_N, CTX, 4, HD, &al, m.sA[l], CUDA_R_16BF, HD, m.sB[l],
                               CUDA_R_16BF, HD, &zero, m.sC[l], CUDA_R_16BF, CTX, nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        k_softmax<<<m.B * m.nq, 1024, 0, s>>>(m.S, CTX);
        CB(cublasGemmBatchedEx(m.e->h, CUBLAS_OP_N, CUBLAS_OP_N, HD, 4, CTX, &one, m.oA[l], CUDA_R_16BF, HD, m.oB[l],
                               CUDA_R_16BF, CTX, &zero, m.oC[l], CUDA_R_16BF, HD, nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        gemm(m, m.attn, m.Wo[l], m.pa, m.nq * HD, HID);
        sync_peer(m, 2 * l);
        k_add<<<g, 256, 0, s>>>(m.h, m.pa, m.peer ? m.peer->pa : nullptr, (size_t)m.B * HID);
        k_rmsnorm<<<m.B, 256, 0, s>>>(m.h, m.x, HID);
        gemm(m, m.x, m.Wgu[l], m.gu, HID, 2 * m.inter);
        k_silu_mul<<<g, 256, 0, s>>>(m.gu, m.act, m.inter, m.B);
        gemm(m, m.act, m.Wdn[l], m.pm, m.inter, HID);
        sync_peer(m, 2 * l + 1);
        k_add<<<g, 256, 0, s>>>(m.h, m.pm, m.peer ? m.peer->pm : nullptr, (size_t)m.B * HID);
    }
    k_rmsnorm<<<m.B, 256, 0, s>>>(m.h, m.x, HID);
    gemm(m, m.x, m.Wlm, m.logits, HID, m.vocab);
    sync_peer(m, 2 * NL);
}
bool use_graphs = true;
void capture(Model &m) {
    if (!use_graphs) return;
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(m.e->s, cudaStreamCaptureModeRelaxed));
    step(m);
    CK(cudaStreamEndCapture(m.e->s, &gr));
    CK(cudaGraphInstantiate(&m.graph, gr, 0));
    CK(cudaGraphDestroy(gr));
}
void launch(Model &m) { if (m.graph) CK(cudaGraphLaunch(m.graph, m.e->s)); else step(m); }

int main() {
    CK(cudaSetDevice(dev));
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&D, cudaDevAttrLocalityDomainCount, dev));
    printf("INFO sms=%d domains=%d\n", sms, D);
    if (D < 2) { printf("INFO fewer than 2 locality domains, nothing to compare\n"); return 0; }
    if (getenv("EAGER")) use_graphs = false;
    Exec ALL, ALL2; ALL.sms = ALL2.sms = sms;
    CK(cudaStreamCreateWithFlags(&ALL.s, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&ALL2.s, cudaStreamNonBlocking));
    std::vector<Exec> die(D);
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
        pools.resize(D);
        for (int i = 0; i < D; i++) {
            cudaMemPoolProps pp = {}; pp.allocType = cudaMemAllocationTypePinned;
            pp.location.type = cudaMemLocationTypeDeviceLocalityDomain;
            pp.location.localized.deviceId = (unsigned char)dev; pp.location.localized.localityDomainId = (unsigned char)i;
            CK(cudaMemPoolCreate(&pools[i], &pp));
            uint64_t thr = UINT64_MAX; CK(cudaMemPoolSetAttribute(pools[i], cudaMemPoolAttrReleaseThreshold, &thr));
        }
    }
    for (Exec *e : {&ALL, &ALL2, &die[0], &die[1]}) {
        CB(cublasCreate(&e->h)); CB(cublasSetStream(e->h, e->s));
        CK(cudaMalloc(&e->ws, WS)); CB(cublasSetWorkspace(e->h, e->ws, WS));
    }
    int ver = 0; CB(cublasGetVersion(ALL.h, &ver)); printf("INFO cublas %d\n", ver);
    unsigned *flags, *ctrs; CK(cudaMalloc(&flags, 2 * (2 * NL + 1) * 4)); CK(cudaMalloc(&ctrs, 2 * 4));

    // graphs keep the green context: the SMs a captured kernel runs on must match the eager run's
    if (use_graphs) {
        int nblk = die[0].sms * 8; int *ids; CK(cudaMalloc(&ids, nblk * 4));
        std::vector<int> h(nblk); std::set<int> eager, graphed;
        for (int r = 0; r < 20; r++) { k_smid<<<nblk, 32, 0, die[0].s>>>(ids); CK(cudaStreamSynchronize(die[0].s));
            CK(cudaMemcpy(h.data(), ids, nblk * 4, cudaMemcpyDeviceToHost)); eager.insert(h.begin(), h.end()); }
        cudaGraph_t gr; cudaGraphExec_t ge;
        if (cudaStreamBeginCapture(die[0].s, cudaStreamCaptureModeRelaxed) != cudaSuccess) use_graphs = false;
        else {
            k_smid<<<nblk, 32, 0, die[0].s>>>(ids);
            if (cudaStreamEndCapture(die[0].s, &gr) != cudaSuccess || cudaGraphInstantiate(&ge, gr, 0) != cudaSuccess) use_graphs = false;
            else for (int r = 0; r < 20; r++) { CK(cudaGraphLaunch(ge, die[0].s)); CK(cudaStreamSynchronize(die[0].s));
                CK(cudaMemcpy(h.data(), ids, nblk * 4, cudaMemcpyDeviceToHost)); graphed.insert(h.begin(), h.end()); }
        }
        cudaGetLastError();
        printf("INFO smid die0 eager %zu SMs [%d..%d], graph %zu SMs [%d..%d], same=%d\n", eager.size(), *eager.begin(),
               *eager.rbegin(), graphed.size(), graphed.empty() ? -1 : *graphed.begin(), graphed.empty() ? -1 : *graphed.rbegin(),
               (int)(eager == graphed));
        if (eager != graphed) use_graphs = false;
        CK(cudaFree(ids));
    }
    printf("INFO graphs=%d\n", (int)use_graphs); fflush(stdout);

    const char *names[] = {"stock", "split", "split_striped", "rep_shared", "rep_split", "rep_striped"};
    for (int B : {1, 8, 32}) {
        for (int p = 0; p < 6; p++) {
            if (p >= 3 && B < 2) continue;
            std::vector<Model> ms;
            auto mk = [&](Exec *e, int dom, int b, int tp) { Model m; m.e = e; m.dom = dom; m.B = b; m.tp_rank = tp;
                int k = tp < 0 ? 1 : 2; m.nq = NQ / k; m.nkv = NKV / k; m.inter = INTER / k; m.vocab = VOCAB / k;
                m.flags = flags; m.ctr = ctrs + (tp < 0 ? 0 : tp); return m; };
            if (p == 0) ms.push_back(mk(&ALL, -1, B, -1));
            if (p == 1 || p == 2) for (int i = 0; i < 2; i++) ms.push_back(mk(&die[i], p == 1 ? i : -1, B, i));
            if (p == 3) { ms.push_back(mk(&ALL, -1, B / 2, -1)); ms.push_back(mk(&ALL2, -1, B / 2, -1)); }
            if (p >= 4) for (int i = 0; i < 2; i++) ms.push_back(mk(&die[i], p == 4 ? i : -1, B / 2, -1));
            if (ms.size() == 2 && ms[0].tp_rank >= 0) { ms[0].peer = &ms[1]; ms[1].peer = &ms[0]; }
            for (auto &m : ms) { m.ctr = ctrs + (&m - &ms[0]); build(m); }
            CK(cudaMemset(flags, 0, 2 * (2 * NL + 1) * 4)); CK(cudaMemset(ctrs, 0, 8)); CK(cudaDeviceSynchronize());
            for (auto &m : ms) capture(m);
            auto run = [&](int n) { for (int i = 0; i < n; i++) for (auto &m : ms) launch(m);
                                    for (auto &m : ms) CK(cudaStreamSynchronize(m.e->s)); };
            run(WARMUP);
            std::vector<double> t;
            for (int r = 0; r < TRIALS; r++) { double t0 = now(); run(STEPS); t.push_back((now() - t0) / STEPS); }
            double ms_step = median(t) * 1e3; size_t bytes = 0; int seqs = B;
            for (auto &m : ms) bytes += m.bytes_read;
            printf("RESULT decode_b%d %s tokps %.1f ms_step %.3f GBps %.1f\n", B, names[p], seqs / (ms_step / 1e3), ms_step,
                   bytes / (ms_step / 1e3) / 1e9);
            fflush(stdout);
            double w0 = wall(), t0 = now(); int n = 0;
            while (now() - t0 < POWER_WINDOW_S) { run(5); n += 5; }
            double t1 = now();
            printf("POWER_WINDOW decode_b%d_%s %.3f %.3f %d\n", B, names[p], w0, wall(), n);
            printf("RESULT decode_b%d %s tokps_3s %.1f\n", B, names[p], seqs * n / (t1 - t0)); fflush(stdout);
            CK(cudaGetLastError());
            for (auto &m : ms) release(m);
            for (int i = 0; i < D; i++) CK(cudaMemPoolTrimTo(pools[i], 0));
        }
    }
    printf("INFO done\n");
    return 0;
}
