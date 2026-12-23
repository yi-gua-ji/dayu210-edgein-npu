// E4c: complete single-layer (full_attention, layer 3) custom runtime loop.
// RMSNorm -> NPU f3_qkv -> q/k norm + RoPE(partial 0.25) + GQA SDPA + gate
// -> NPU f3_o -> residual -> RMSNorm -> NPU f3_mlp_up -> CPU SiLU -> NPU f3_mlp_down -> residual
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "rknn_api.h"

#define M 64
#define HQ 8
#define HKV 2
#define HD 256
#define ROT 64
#define HID 2048
#define FFN 6144
#define EPS 1e-6f
#define QDIM 4096
#define KVDIM 512

static int g_fp16 = 0;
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
static float half2f(unsigned short h) {
    unsigned int s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { e = 1; while (!(m & 0x400u)) { m <<= 1; e--; } m &= 0x3ffu;
               f = s | ((e + 112u) << 23) | (m << 13); }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
}
static unsigned short f2half(float f) {
    unsigned int u; memcpy(&u, &f, 4);
    unsigned int sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
    unsigned int mant = (u >> 13) & 0x3ffu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7c00u);
    return (unsigned short)(sign | ((unsigned int)exp << 10) | mant);
}
static inline float fast_exp(float x) { return exp2f(x * 1.4426950408889634f); }
static inline float silu(float x) { return x / (1.0f + fast_exp(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + fast_exp(-x)); }

static float qnt_scale(const rknn_tensor_attr *a) {
    if (a->qnt_type == RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f, -a->fl);
    if (a->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale > 0) return a->scale;
    return 1.0f / 64.0f;
}
typedef struct {
    rknn_context ctx; rknn_tensor_mem *imem, *omem[8];
    rknn_tensor_attr ia, oa[8]; float *out_f[8]; size_t out_n[8], isz;
} RK;
static int rk_load(RK *r, const char *path, size_t in_elems, const size_t *out_elems, int n_out) {
    memset(r, 0, sizeof(*r));
    if (rknn_init(&r->ctx, (void *)path, 0, 0, NULL) < 0) { printf("rknn_init fail %s\n", path); return 1; }
    rknn_set_core_mask(r->ctx, RKNN_NPU_CORE_0_1_2);
    memset(&r->ia, 0, sizeof(r->ia)); r->ia.index = 0;
    rknn_query(r->ctx, RKNN_QUERY_INPUT_ATTR, &r->ia, sizeof(r->ia));
    r->isz = in_elems * (r->ia.type == RKNN_TENSOR_INT8 ? 1 : (r->ia.type == RKNN_TENSOR_FLOAT16 ? 2 : sizeof(float)));
    r->imem = rknn_create_mem(r->ctx, r->isz);
    rknn_set_io_mem(r->ctx, r->imem, &r->ia);
    for (int i = 0; i < n_out; i++) {
        memset(&r->oa[i], 0, sizeof(r->oa[i])); r->oa[i].index = i;
        rknn_query(r->ctx, RKNN_QUERY_OUTPUT_ATTR, &r->oa[i], sizeof(r->oa[i]));
        int esz = (r->oa[i].type == RKNN_TENSOR_INT8) ? 1 : (r->oa[i].type == RKNN_TENSOR_FLOAT16 ? 2 : sizeof(float));
        r->omem[i] = rknn_create_mem(r->ctx, out_elems[i] * esz);
        rknn_set_io_mem(r->ctx, r->omem[i], &r->oa[i]);
        r->out_n[i] = out_elems[i];
        r->out_f[i] = (float *)malloc(out_elems[i] * sizeof(float));
    }
    return 0;
}
static void rk_run(RK *r, const float *in) {
    if (r->ia.type == RKNN_TENSOR_INT8) {
        float sc = qnt_scale(&r->ia);
        int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
        signed char *p = (signed char *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz; i++) {
            float v = in[i] / sc + zp;
            p[i] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)roundf(v));
        }
    } else if (r->ia.type == RKNN_TENSOR_FLOAT16) {
        unsigned short *p = (unsigned short *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz / 2; i++) p[i] = f2half(in[i]);
    } else memcpy(r->imem->virt_addr, in, r->isz);
    rknn_run(r->ctx, NULL);
    for (int i = 0; r->out_f[i]; i++) {
        if (r->oa[i].type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = half2f(p[j]);
        } else if (r->oa[i].type == RKNN_TENSOR_INT8) {
            float sc = qnt_scale(&r->oa[i]);
            int zp = (r->oa[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->oa[i].zp : 0;
            signed char *p = (signed char *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = (float)(p[j] - zp) * sc;
        } else memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
    }
}
static void rmsnorm(const float *x, const float *w, float *o, int rows, int cols) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const float *xp = x + r * cols;
        float var = 0;
        for (int c = 0; c < cols; c++) var += xp[c] * xp[c];
        float inv = 1.0f / sqrtf(var / cols + EPS);
        for (int c = 0; c < cols; c++) o[r * cols + c] = xp[c] * inv * (1.0f + w[c]);
    }
}
static double cosine(const float *a, const float *b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; i++) { dot += (double)a[i]*b[i]; na += (double)a[i]*a[i]; nb += (double)b[i]*b[i]; }
    return dot / (sqrt(na) * sqrt(nb));
}

// full attention kernel: q_proj[64,4096], k_proj[64,512], v_proj[64,512] -> ao[64,2048]
static void full_attn_kernel(const float *qp, const float *kp, const float *vp,
                             const float *wq, const float *wk,
                             const float *cos_t, const float *sin_t, float *ao) {
    // q_norm on query half [64,8,256]; k_norm [64,2,256], then RoPE on first 64 dims
    float *q = (float *)malloc(M * HQ * HD * sizeof(float));
    float *k = (float *)malloc(M * HKV * HD * sizeof(float));
    float *v = (float *)malloc(M * HKV * HD * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < M; t++) {
        const float *ct = cos_t + t * ROT, *st = sin_t + t * ROT;
        for (int h = 0; h < HQ; h++) {
            float *dst = q + (t * HQ + h) * HD;
            const float *src = qp + t * QDIM + h * (HD * 2);  // [q(256), gate(256)] per head
            float var = 0; for (int d = 0; d < HD; d++) var += src[d] * src[d];
            float inv = 1.0f / sqrtf(var / HD + EPS);
            for (int d = 0; d < HD; d++) dst[d] = src[d] * inv * (1.0f + wq[d]);
            for (int d = 0; d < ROT / 2; d++) {
                float a = dst[d], b = dst[d + ROT / 2];
                dst[d] = a * ct[d] - b * st[d];
                dst[d + ROT / 2] = b * ct[d + ROT / 2] + a * st[d + ROT / 2];
            }
        }
        for (int h = 0; h < HKV; h++) {
            float *dst = k + (t * HKV + h) * HD;
            const float *src = kp + t * KVDIM + h * HD;
            float var = 0; for (int d = 0; d < HD; d++) var += src[d] * src[d];
            float inv = 1.0f / sqrtf(var / HD + EPS);
            for (int d = 0; d < HD; d++) dst[d] = src[d] * inv * (1.0f + wk[d]);
            for (int d = 0; d < ROT / 2; d++) {
                float a = dst[d], b = dst[d + ROT / 2];
                dst[d] = a * ct[d] - b * st[d];
                dst[d + ROT / 2] = b * ct[d + ROT / 2] + a * st[d + ROT / 2];
            }
            memcpy(v + (t * HKV + h) * HD, vp + t * KVDIM + h * HD, HD * sizeof(float));
        }
    }
    // GQA SDPA: 8 q heads, 2 kv heads (4 q heads per kv head), causal, scaling=1/sqrt(256)
    const float scale = 1.0f / sqrtf((float)HD);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < HQ; h++) {
        int kh = h / (HQ / HKV);
        for (int i = 0; i < M; i++) {
            const float *qi = q + (i * HQ + h) * HD;
            float scores[64];
            for (int j = 0; j <= i; j++) {
                const float *kj = k + (j * HKV + kh) * HD;
                float s = 0; for (int d = 0; d < HD; d++) s += qi[d] * kj[d];
                scores[j] = s * scale;
            }
            float mx = scores[0]; for (int j = 1; j <= i; j++) if (scores[j] > mx) mx = scores[j];
            float sum = 0;
            for (int j = 0; j <= i; j++) { scores[j] = fast_exp(scores[j] - mx); sum += scores[j]; }
            float *out = ao + (i * HQ + h) * HD;
            memset(out, 0, HD * sizeof(float));
            for (int j = 0; j <= i; j++) {
                float p = scores[j] / sum;
                const float *vj = v + (j * HKV + kh) * HD;
                for (int d = 0; d < HD; d++) out[d] += p * vj[d];
            }
        }
    }
    {
        FILE *f = fopen("/data/local/tmp/rkllm-npu/e4c/dbg_q.bin", "wb"); if (f) { fwrite(q, sizeof(float), M*HQ*HD, f); fclose(f); }
        f = fopen("/data/local/tmp/rkllm-npu/e4c/dbg_k.bin", "wb"); if (f) { fwrite(k, sizeof(float), M*HKV*HD, f); fclose(f); }
        f = fopen("/data/local/tmp/rkllm-npu/e4c/dbg_v.bin", "wb"); if (f) { fwrite(v, sizeof(float), M*HKV*HD, f); fclose(f); }
    }
    free(q); free(k); free(v);
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [fp16]\n", argv[0]); return 1; }
    g_fp16 = (argc > 2 && strcmp(argv[2], "fp16") == 0);
    const char *dir = argv[1];
    char p[512];
#define RKNN(n) (snprintf(p,sizeof(p),"%s/%s%s.rknn",dir,n,g_fp16?"":"_w8a8"),p)
    float *x = load_f32(dir, "in_x", M*HID);
    float *w_in_ln = load_f32(dir, "w_in_ln", HID);
    float *w_post_ln = load_f32(dir, "w_post_ln", HID);
    float *wq = load_f32(dir, "w_q_norm", HD);
    float *wk = load_f32(dir, "w_k_norm", HD);
    float *ref_h = load_f32(dir, "ref_h", M*HID);
    float *ref_ao = load_f32(dir, "ref_ao", M*HID);
    float *ref_ao_raw = load_f32(dir, "ref_ao_raw", M*HID);
    float *ref_gate_sig = load_f32(dir, "ref_gate_sig", M*HID);
    float *ref_x1 = load_f32(dir, "ref_x1", M*HID);
    float *ref_out = load_f32(dir, "ref_out", M*HID);

    RK r_qkv, r_o, r_mu, r_md;
    size_t qkv_out[3] = {M*QDIM, M*KVDIM, M*KVDIM};
    size_t mu_out[2] = {M*FFN, M*FFN};
    size_t o_out[1] = {M*HID};
    if (rk_load(&r_qkv, RKNN("f3_qkv"), M*HID, qkv_out, 3)) return 1;
    if (rk_load(&r_o, RKNN("f3_o"), M*HID, o_out, 1)) return 1;
    if (rk_load(&r_mu, RKNN("f3_mlp_up"), M*HID, mu_out, 2)) return 1;
    if (rk_load(&r_md, RKNN("f3_mlp_down"), M*FFN, o_out, 1)) return 1;

    // precompute RoPE cos/sin: theta=1e7, partial=0.25 -> ROT=64, inv_freq[32]
    float inv_freq[ROT / 2], cos_t[M * ROT], sin_t[M * ROT];
    for (int i = 0; i < ROT / 2; i++) inv_freq[i] = 1.0f / powf(1e7f, (float)(2 * i) / (float)ROT);
    for (int t = 0; t < M; t++) for (int i = 0; i < ROT; i++) {
        float f = (float)t * inv_freq[i % (ROT / 2)];
        cos_t[t * ROT + i] = cosf(f); sin_t[t * ROT + i] = sinf(f);
    }

    double t0 = now_ms();
    float *h = (float *)malloc(M*HID*sizeof(float)), *ao = (float *)malloc(M*HID*sizeof(float));
    float *ao_g = (float *)malloc(M*HID*sizeof(float)), *x1 = (float *)malloc(M*HID*sizeof(float));
    float *h2 = (float *)malloc(M*HID*sizeof(float)), *act = (float *)malloc(M*FFN*sizeof(float));
    float *out = (float *)malloc(M*HID*sizeof(float));
    double s = now_ms(); rmsnorm(x, w_in_ln, h, M, HID); double t_ln1 = now_ms() - s;
    printf("  cos_h=%.6f\n", cosine(h, ref_h, M*HID));
    s = now_ms(); rk_run(&r_qkv, h); double t_qkv = now_ms() - s;
    s = now_ms(); full_attn_kernel(r_qkv.out_f[0], r_qkv.out_f[1], r_qkv.out_f[2], wq, wk, cos_t, sin_t, ao);
    double t_sdpa = now_ms() - s;
    // q_proj output [64,8,512]: per head [q(256), gate(256)]
    for (int t = 0; t < M; t++) for (int h = 0; h < HQ; h++) for (int d = 0; d < HD; d++)
        ao_g[t * HID + h * HD + d] = ao[t * HID + h * HD + d] *
            sigmoid(r_qkv.out_f[0][t * QDIM + h * (HD * 2) + HD + d]);
    {
        float *gs = (float *)malloc(M*HID*sizeof(float));
        for (int t=0;t<M;t++) for(int h=0;h<HQ;h++) for(int d=0;d<HD;d++)
            gs[t*HID+h*HD+d] = sigmoid(r_qkv.out_f[0][t*QDIM+h*(HD*2)+HD+d]);
        printf("  cos_sdpa_raw=%.6f cos_gate_sig=%.6f cos_sdpa_gated=%.6f\n",
               cosine(ao, ref_ao_raw, M*HID), cosine(gs, ref_gate_sig, M*HID), cosine(ao_g, ref_ao, M*HID));
        free(gs);
    }
    s = now_ms(); rk_run(&r_o, ao_g); double t_o = now_ms() - s;
    for (int i = 0; i < M*HID; i++) x1[i] = x[i] + r_o.out_f[0][i];
    printf("  cos_x1=%.6f\n", cosine(x1, ref_x1, M*HID));
    s = now_ms(); rmsnorm(x1, w_post_ln, h, M, HID); double t_ln2 = now_ms() - s;
    s = now_ms(); rk_run(&r_mu, h); double t_mu = now_ms() - s;
    s = now_ms();
    #pragma omp parallel for schedule(static)
    for (int i=0;i<M*FFN;i++) act[i] = silu(r_mu.out_f[0][i]) * r_mu.out_f[1][i];
    double t_silu = now_ms() - s;
    s = now_ms(); rk_run(&r_md, act); double t_md = now_ms() - s;
    for (int i = 0; i < M*HID; i++) out[i] = x1[i] + r_md.out_f[0][i];
    printf("E4C RESULT: cos_out=%.6f\n", cosine(out, ref_out, M*HID));
    double na=0,nb=0; for(int i=0;i<M*HID;i++){na+=(double)out[i]*out[i]; nb+=(double)ref_out[i]*ref_out[i];}
    printf("  out_norm=%.5f ref_norm=%.5f\n", sqrt(na), sqrt(nb));
    printf("  ln1=%.3f qkv=%.3f sdpa=%.3f o=%.3f ln2=%.3f mlp_up=%.3f silu=%.3f mlp_down=%.3f TOTAL=%.3f ms\n",
           t_ln1, t_qkv, t_sdpa, t_o, t_ln2, t_mu, t_silu, t_md, now_ms()-t0);
    fflush(stdout);
    return 0;
}
