// E3: GatedDeltaNet single-layer CPU/NEON implementation (M=64, 16 heads, k=v=128).
// Matches transformers 5.12.1 Qwen3_5GatedDeltaNet + torch_chunk_gated_delta_rule.
// Usage: e3_gdn <dir_with_bin_files>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define M 64
#define H 16
#define D 128
#define QKV 6144
#define HID 2048
#define EPS 1e-6f

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static float *load_f32(const char *dir, const char *name, size_t n) {
    char path[512]; snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("open fail %s\n", path); exit(1); }
    float *p = (float *)malloc(n * sizeof(float));
    if (fread(p, sizeof(float), n, f) != n) { printf("read fail %s\n", path); exit(1); }
    fclose(f); return p;
}

static inline float fast_exp(float x) { return exp2f(x * 1.4426950408889634f); }
static inline float silu(float x) { return x / (1.0f + fast_exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + fast_exp(-x)); }
static inline float softplus(float x) { return x > 20 ? x : log1pf(fast_exp(x)); }

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir>\n", argv[0]); return 1; }
    const char *dir = argv[1];
    float *qkv = load_f32(dir, "in_qkv", M * QKV);
    float *z   = load_f32(dir, "in_z", M * HID);
    float *b   = load_f32(dir, "in_b", M * H);
    float *a   = load_f32(dir, "in_a", M * H);
    float *wc  = load_f32(dir, "w_conv", QKV * 4);
    float *Alog = load_f32(dir, "w_A_log", H);
    float *dtb = load_f32(dir, "w_dt_bias", H);
    float *nw  = load_f32(dir, "w_norm", D);
    float *ref = load_f32(dir, "ref_core", M * HID);

    // 1. depthwise causal conv1d (kernel=4) + SiLU over 6144 channels
    float *mqkv = (float *)malloc(M * QKV * sizeof(float));
    double t0 = now_ms();
    // token-major loop: contiguous access over 6144 channels for all 3 streams
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < M; t++) {
        float *out = mqkv + t * QKV;
        const float *x0 = (t >= 3) ? (qkv + (t - 3) * QKV) : NULL;
        const float *x1 = (t >= 2) ? (qkv + (t - 2) * QKV) : NULL;
        const float *x2 = (t >= 1) ? (qkv + (t - 1) * QKV) : NULL;
        const float *x3 = qkv + t * QKV;
        for (int c = 0; c < QKV; c++) {
            const float *w = wc + c * 4;
            float s = w[3] * x3[c];
            if (x2) s += w[2] * x2[c];
            if (x1) s += w[1] * x1[c];
            if (x0) s += w[0] * x0[c];
            out[c] = silu(s);
        }
    }
    double t_conv = now_ms() - t0;

    // 2. beta, g, decay cumsum, l2norm q/k
    float *beta = (float *)malloc(M * H * sizeof(float));
    float *gcum = (float *)malloc(M * H * sizeof(float));
    float *decay = (float *)malloc(M * M * H * sizeof(float));  // [h][i][j]
    float *q = (float *)malloc(M * H * D * sizeof(float));
    float *k = (float *)malloc(M * H * D * sizeof(float));
    float *v = (float *)malloc(M * H * D * sizeof(float));
    // head-major contiguous [h][t][d] for chunk GEMMs
    float *qh = (float *)malloc(H * M * D * sizeof(float));
    float *kh = (float *)malloc(H * M * D * sizeof(float));
    float *vh = (float *)malloc(H * M * D * sizeof(float));

    t0 = now_ms();
    const float qscale = 1.0f / sqrtf((float)D);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        float gacc = 0;
        for (int t = 0; t < M; t++) {
            beta[t * H + h] = sigmoid(b[t * H + h]);
            float g = -expf(Alog[h]) * softplus(a[t * H + h] + dtb[h]);
            gacc += g;
            gcum[t * H + h] = gacc;
            for (int j = 0; j <= t; j++)
                decay[(h * M + t) * M + j] = expf(gacc - gcum[j * H + h]);
            for (int j = t + 1; j < M; j++) decay[(h * M + t) * M + j] = 0;
        }
        // l2norm q,k over D=128, q scaled
        for (int t = 0; t < M; t++) {
            float *qp = q + (t * H + h) * D;
            float *kp = k + (t * H + h) * D;
            float *vp = v + (t * H + h) * D;
            const float *src = mqkv + t * QKV;
            float sq = 0, sk = 0;
            for (int d = 0; d < D; d++) {
                qp[d] = src[h * D + d];      sq += qp[d] * qp[d];
                kp[d] = src[D * H + h * D + d]; sk += kp[d] * kp[d];
                vp[d] = src[2 * D * H + h * D + d];
            }
            float rq = qscale / sqrtf(sq + EPS), rk = 1.0f / sqrtf(sk + EPS);
            for (int d = 0; d < D; d++) {
                qp[d] *= rq; kp[d] *= rk;
                qh[(h * M + t) * D + d] = qp[d];
                kh[(h * M + t) * D + d] = kp[d];
                vh[(h * M + t) * D + d] = vp[d];
            }
        }
    }
    double t_prep = now_ms() - t0;

    // 3. chunk delta rule (single chunk of 64), parallel over 16 heads
    float *core = (float *)calloc(M * HID, sizeof(float));
    t0 = now_ms();
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        const float * __restrict__ qhh = qh + h * M * D;
        const float * __restrict__ khh = kh + h * M * D;
        const float * __restrict__ vhh = vh + h * M * D;
        float A[64][64];  // chunk-internal lower-triangular matrix
        for (int i = 0; i < M; i++) for (int j = 0; j < M; j++) A[i][j] = 0;
        float kb[64][D], vb[64][D], vt[64][D];
        for (int i = 0; i < M; i++) {
            float bi = beta[i * H + h];
            for (int d = 0; d < D; d++) {
                kb[i][d] = khh[i * D + d] * bi;
                vb[i][d] = vhh[i * D + d] * bi;
            }
        }
        // A_raw[i,j] = -(k_beta[i] . k[j]) * decay[i,j], strict lower triangle
        for (int i = 0; i < M; i++) {
            for (int j = 0; j <= i; j++) {
                float s = 0;
                const float *kj = khh + j * D;
                for (int d = 0; d < D; d++) s += kb[i][d] * kj[d];
                A[i][j] = (j < i) ? (-s * decay[(h * M + i) * M + j]) : 0.0f;
            }
        }
        // WY recurrence: A[i,j] += sum_m A[i,m]*A[m,j], then A += eye (all i incl. 0)
        for (int i = 1; i < M; i++) {
            for (int j = 0; j < i; j++) {
                float s = 0;
                for (int m = j; m < i; m++) s += A[i][m] * A[m][j];
                A[i][j] += s;
            }
        }
        for (int i = 0; i < M; i++) A[i][i] += 1.0f;
        // v_tilde = A @ v_beta
        for (int i = 0; i < M; i++) {
            for (int d = 0; d < D; d++) {
                float s = 0;
                for (int j = 0; j <= i; j++) s += A[i][j] * vb[j][d];
                vt[i][d] = s;
            }
        }
        // core_out = (q @ k^T * decay) @ v_tilde: first QK[64,64], then GEMM
        float QK[64][64];
        for (int i = 0; i < M; i++) {
            const float *qp = qhh + i * D;
            for (int j = 0; j <= i; j++) {
                const float *kj = khh + j * D;
                float s = 0;
                for (int e = 0; e < D; e++) s += qp[e] * kj[e];
                QK[i][j] = s * decay[(h * M + i) * M + j];
            }
            for (int j = i + 1; j < M; j++) QK[i][j] = 0;
        }
        for (int i = 0; i < M; i++) {
            float *out = core + (i * H + h) * D;
            for (int d = 0; d < D; d++) {
                float s = 0;
                for (int j = 0; j <= i; j++) s += QK[i][j] * vt[j][d];
                out[d] = s;
            }
        }
    }
    double t_chunk = now_ms() - t0;
    // 4. RMSNormGated: w_norm * RMSNorm(core, eps) * silu(z), per head_v_dim=128
    t0 = now_ms();
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < M; t++) {
        for (int h = 0; h < H; h++) {
            float *cp = core + (t * H + h) * D;
            float *zp = z + (t * H + h) * D;
            float var = 0;
            for (int d = 0; d < D; d++) var += cp[d] * cp[d];
            float r = 1.0f / sqrtf(var / D + EPS);
            for (int d = 0; d < D; d++) cp[d] = nw[d] * (cp[d] * r) * silu(zp[d]);
        }
    }
    double t_norm = now_ms() - t0;

    // compare to PyTorch reference
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * HID; i++) {
        dot += (double)core[i] * ref[i];
        na += (double)core[i] * core[i];
        nb += (double)ref[i] * ref[i];
    }
    printf("E3 RESULT: conv=%.3f ms prep=%.3f ms chunk=%.3f ms norm=%.3f ms TOTAL=%.3f ms\n",
           t_conv, t_prep, t_chunk, t_norm, t_conv + t_prep + t_chunk + t_norm);
    printf("  cosine=%.6f  norm=%.6f ref=%.6f\n", dot / (sqrt(na) * sqrt(nb)), sqrt(na), sqrt(nb));
    fflush(stdout);
    FILE *f = fopen("/data/local/tmp/rkllm-npu/e3/out_core.bin", "wb");
    if (f) { fwrite(core, sizeof(float), M * HID, f); fclose(f); }
    return 0;
}
