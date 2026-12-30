// E4b: full 24-layer Thinker custom runtime forward (W8A8 NPU GEMM + CPU attention kernels).
// Verifies per-layer cosine against PyTorch float32 reference from e4b_calib.py.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <pthread.h>
#include <arm_neon.h>
#include "rknn_api.h"

#define CH 64
#define NL 24
#define H 16
#define D 128
#define QKV 6144
#define HID 2048
#define FFN 6144
#define HQ 8
#define HKV 2
#define HD 256
#define ROT 64
#define QDIM 4096
#define KVDIM 512
#define VOCAB 248320
#define LMHEAD_SPLIT 32
#define VCHUNK (VOCAB / LMHEAD_SPLIT)
#define EPS 1e-6f

static int g_dbg = 0, g_cur_layer = 0, g_qnt_checked = 0;
static int g_mode = 0;  // 0=verify, 1=bench, 2=profile
static int g_core0 = 0;
static double g_quant_ms = 0, g_npu_ms = 0, g_dequant_ms = 0;
static pthread_mutex_t g_npu_mu = PTHREAD_MUTEX_INITIALIZER;
#define MAXSEQ 1024
static const char *g_dir = ".";
static char g_rknn_path[640];
#define RKNN(n) (snprintf(g_rknn_path, sizeof(g_rknn_path), "%s/%s_w8a8.rknn", g_dir, n), g_rknn_path)
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static float *load_f32(const char *dir, const char *name, size_t n) {
    char path[640]; snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("open fail %s\n", path); exit(1); }
    float *p = (float *)malloc(n * sizeof(float));
    if (fread(p, sizeof(float), n, f) != n) { printf("read fail %s\n", path); exit(1); }
    fclose(f); return p;
}
static void dump_f32(const char *dir, const char *name, const float *p, size_t n) {
    char path[640]; snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *f = fopen(path, "wb"); if (!f) { printf("write fail %s\n", path); exit(1); }
    fwrite(p, sizeof(float), n, f); fclose(f);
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
static inline float softplus(float x) { return x > 20 ? x : log1pf(fast_exp(x)); }

// E3b: NEON vectorized exp2 / sigmoid / silu (5th-order poly on [-0.5,0.5], 2 Newton steps)
static inline float32x4_t vexp2_fast(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-126.0f), vminq_f32(vdupq_n_f32(126.0f), x));
    float32x4_t n = vrndnq_f32(x), f = vsubq_f32(x, n);
    int32x4_t ebits = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    float32x4_t p = vdupq_n_f32(0.00133336f);
    p = vfmaq_f32(vdupq_n_f32(0.00961813f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.05550411f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.24022651f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.69314718f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    return vmulq_f32(vreinterpretq_f32_s32(ebits), p);
}
static inline float32x4_t vsigmoid_fast(float32x4_t x) {
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f),
                   vexp2_fast(vmulq_f32(vdupq_n_f32(-1.4426950408889634f), x)));
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.0f), vmulq_f32(d, r)));
    r = vmulq_f32(r, vsubq_f32(vdupq_n_f32(2.0f), vmulq_f32(d, r)));
    return r;
}
static inline float32x4_t vsilu_fast(float32x4_t x) { return vmulq_f32(x, vsigmoid_fast(x)); }

// NEON INT8 <-> float32 quant/dequant (8 lanes at a time)
static inline void neon_dequant8(const signed char *p, float *o, int n, float sc, int zp) {
    float32x4_t vsc = vdupq_n_f32(sc), vzp = vdupq_n_f32((float)zp);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t s = vmovl_s8(vld1_s8(p + i));
        float32x4_t lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s)));
        float32x4_t hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(s)));
        vst1q_f32(o + i, vmulq_f32(vsubq_f32(lo, vzp), vsc));
        vst1q_f32(o + i + 4, vmulq_f32(vsubq_f32(hi, vzp), vsc));
    }
    for (; i < n; i++) o[i] = (float)(p[i] - zp) * sc;
}
static inline void neon_quant8(const float *in, signed char *p, int n, float sc, int zp) {
    float32x4_t vinv = vdupq_n_f32(1.0f / sc), vzp = vdupq_n_f32((float)zp);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = vrndaq_f32(vaddq_f32(vmulq_f32(vld1q_f32(in + i), vinv), vzp));
        float32x4_t b = vrndaq_f32(vaddq_f32(vmulq_f32(vld1q_f32(in + i + 4), vinv), vzp));
        int16x4_t lo = vqmovn_s32(vcvtq_s32_f32(a));
        int16x4_t hi = vqmovn_s32(vcvtq_s32_f32(b));
        vst1_s8(p + i, vqmovn_s16(vcombine_s16(lo, hi)));
    }
    for (; i < n; i++) {
        float v = in[i] / sc + zp;
        p[i] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)roundf(v));
    }
}

// numerical regression: neon_quant8 vs scalar roundf on half-integers, saturation, zp, tail
static int quant_selftest(void) {
    float scales[5] = {0.0835871f, 0.0259985f, 0.412253f, 1.0f, 0.00790324f};
    int zps[5] = {-7, 69, 98, 0, -62};
    int fail = 0;
    for (int s = 0; s < 5; s++) {
        float in[79]; signed char qn[79], qs[79];
        for (int k = 0; k < 79; k++) {
            float q = (float)((k % 41) - 20) + (k & 1 ? 0.5f : -0.5f);  // half-integer ties
            if (k % 13 == 0) q = 200.0f;   // saturation high
            if (k % 17 == 0) q = -200.0f;  // saturation low
            in[k] = (q - (float)zps[s]) * scales[s];
        }
        neon_quant8(in, qn, 79, scales[s], zps[s]);
        float inv = 1.0f / scales[s];
        for (int k = 0; k < 79; k++) {
            float v = in[k] * inv + zps[s];
            int r = (int)(v >= 0 ? v + 0.5f : v - 0.5f);  // explicit ties-away (no fast-math roundf)
            qs[k] = (signed char)(r > 127 ? 127 : r < -128 ? -128 : r);
            if (qn[k] != qs[k]) {
                float frac = v - floorf(v);
                int tie = fabsf(frac - 0.5f) < 1e-4f && abs((int)qn[k] - (int)qs[k]) == 1;
                if (!tie) {
                    fail++;
                    if (fail <= 6) printf("  MISMATCH s=%d k=%d v=%.9g neon=%d ref=%d\n", s, k, v, (int)qn[k], (int)qs[k]);
                }
            }
        }
    }
    return fail;
}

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
    rknn_set_core_mask(r->ctx, g_core0 ? RKNN_NPU_CORE_0 : RKNN_NPU_CORE_0_1_2);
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
    if (g_dbg && g_cur_layer == 0) {
        printf("  QNT %-22s in(t=%d q=%d fl=%d sc=%.6g zp=%d) out0(t=%d q=%d fl=%d sc=%.6g zp=%d)\n",
               strrchr(path,'/')+1, r->ia.type, r->ia.qnt_type, r->ia.fl, r->ia.scale, r->ia.zp,
               r->oa[0].type, r->oa[0].qnt_type, r->oa[0].fl, r->oa[0].scale, r->oa[0].zp);
    }
    return 0;
}
static void rk_run(RK *r, const float *in) {
    pthread_mutex_lock(&g_npu_mu);
    double t0 = now_ms();
    if (r->ia.type == RKNN_TENSOR_INT8) {
        float sc = qnt_scale(&r->ia);
        int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
        neon_quant8(in, (signed char *)r->imem->virt_addr, (int)r->isz, sc, zp);
    } else if (r->ia.type == RKNN_TENSOR_FLOAT16) {
        unsigned short *p = (unsigned short *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz / 2; i++) p[i] = f2half(in[i]);
    } else memcpy(r->imem->virt_addr, in, r->isz);
    double t1 = now_ms();
    rknn_run(r->ctx, NULL);
    double t2 = now_ms();
    for (int i = 0; r->out_f[i]; i++) {
        if (r->oa[i].type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = half2f(p[j]);
        } else if (r->oa[i].type == RKNN_TENSOR_INT8) {
            float sc = qnt_scale(&r->oa[i]);
            int zp = (r->oa[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->oa[i].zp : 0;
            neon_dequant8((signed char *)r->omem[i]->virt_addr, r->out_f[i], (int)r->out_n[i], sc, zp);
        } else {
            memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
        }
    }
    g_quant_ms += t1 - t0;
    g_npu_ms += t2 - t1;
    g_dequant_ms += now_ms() - t2;
    pthread_mutex_unlock(&g_npu_mu);
}

// E5.1: 32-shard tied LM Head (248320x2048) W8A8
static RK *g_lm = NULL;
static int lm_head_load(const char *dir, int M) {
    char p[640];
    snprintf(p, sizeof(p), "%s/lm_head_n32_s0_w8a8.rknn", dir);
    FILE *f = fopen(p, "rb");
    if (!f) return 0;
    fclose(f);
    RK *lm = (RK *)calloc(LMHEAD_SPLIT, sizeof(RK));
    size_t out_e[1] = {(size_t)M * VCHUNK};
    for (int k = 0; k < LMHEAD_SPLIT; k++) {
        snprintf(p, sizeof(p), "%s/lm_head_n32_s%d_w8a8.rknn", dir, k);
        if (rk_load(&lm[k], p, (size_t)M * HID, out_e, 1)) return -1;
    }
    g_lm = lm;
    return 1;
}
// P1: quantize + rknn_run only; score INT8 outputs directly (no float32 dequant / logits assembly)
static double lm_head_run(const char *dir, const float *h, int M, int verify) {
    if (!g_lm) return 0;
    double t0 = now_ms(), t_quant = 0, t_npu = 0;
    for (int k = 0; k < LMHEAD_SPLIT; k++) {
        RK *r = &g_lm[k];
        pthread_mutex_lock(&g_npu_mu);
        double q0 = now_ms();
        if (r->ia.type == RKNN_TENSOR_INT8) {
            float sc = qnt_scale(&r->ia);
            int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
            neon_quant8(h, (signed char *)r->imem->virt_addr, (int)r->isz, sc, zp);
        } else if (r->ia.type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->imem->virt_addr;
            for (size_t i = 0; i < r->isz / 2; i++) p[i] = f2half(h[i]);
        } else memcpy(r->imem->virt_addr, h, r->isz);
        t_quant += now_ms() - q0;
        double n0 = now_ms();
        rknn_run(r->ctx, NULL);
        t_npu += now_ms() - n0;
        pthread_mutex_unlock(&g_npu_mu);
    }
    double dt = now_ms() - t0;
    if (verify) {
        float *ref = load_f32(dir, "ref_logits", (size_t)M * VOCAB);
        int32_t *rt = (int32_t *)malloc(M * sizeof(int32_t));
        char p[640]; snprintf(p, sizeof(p), "%s/ref_top1.bin", dir);
        FILE *f = fopen(p, "rb"); fread(rt, sizeof(int32_t), M, f); fclose(f);
        int best_idx[M]; float best_val[M];
        for (int t = 0; t < M; t++) { best_val[t] = -1e30f; best_idx[t] = -1; }
        double dot = 0, na = 0, nb = 0, s0 = now_ms();
        for (int k = 0; k < LMHEAD_SPLIT; k++) {
            RK *r = &g_lm[k];
            float osc = qnt_scale(&r->oa[0]);
            int ozp = (r->oa[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->oa[0].zp : 0;
            signed char *op = (signed char *)r->omem[0]->virt_addr;
            for (int t = 0; t < M; t++) for (int v = 0; v < VCHUNK; v++) {
                int gv = k * VCHUNK + v;
                float a = (r->oa[0].type == RKNN_TENSOR_INT8) ? (float)(op[t*VCHUNK+v] - ozp) * osc
                        : ((float *)r->omem[0]->virt_addr)[t*VCHUNK+v];
                float b = ref[(size_t)t*VOCAB + gv];
                dot += (double)a * b; na += (double)a * a; nb += (double)b * b;
                if (a > best_val[t]) { best_val[t] = a; best_idx[t] = gv; }
            }
        }
        int hit = 0; for (int t = 0; t < M; t++) if (best_idx[t] == rt[t]) hit++;
        printf("E5 LMHEAD DIRECT (32 shards): logits_cos=%.6f top1=%d/%d lm_ms=%.1f (quant=%.1f npu=%.1f score=%.1f)\n",
               dot / (sqrt(na) * sqrt(nb)), hit, M, dt, t_quant, t_npu, now_ms() - s0);
        free(ref); free(rt);
    } else {
        printf("E5 LMHEAD DIRECT latency=%.1f ms (quant=%.1f npu=%.1f)\n", dt, t_quant, t_npu);
    }
    return dt;
}

// fused RMSNorm + INT8 input quantization (skips float intermediate buffer)
static void rmsnorm_quant8(const float *x, const float *w, RK *r, int rows, int cols) {
    float sc = qnt_scale(&r->ia);
    int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
    float vinv = 1.0f / sc, vzpf = (float)zp;
    signed char *dst = (signed char *)r->imem->virt_addr;
    #pragma omp parallel for schedule(static)
    for (int row = 0; row < rows; row++) {
        const float *xp = x + row * cols;
        float32x4_t var = vdupq_n_f32(0.0f);
        for (int c = 0; c < cols; c += 4) {
            float32x4_t v = vld1q_f32(xp + c);
            var = vfmaq_f32(var, v, v);
        }
        float inv = 1.0f / sqrtf(vaddvq_f32(var) / cols + EPS);
        float32x4_t vinvv = vdupq_n_f32(inv), vinvq = vdupq_n_f32(vinv), vzp = vdupq_n_f32(vzpf);
        for (int c = 0; c < cols; c += 8) {
            float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(xp + c), vinvv),
                                      vaddq_f32(vdupq_n_f32(1.0f), vld1q_f32(w + c)));
            float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(xp + c + 4), vinvv),
                                      vaddq_f32(vdupq_n_f32(1.0f), vld1q_f32(w + c + 4)));
            int16x4_t lo = vqmovn_s32(vcvtq_s32_f32(vrndaq_f32(vaddq_f32(vmulq_f32(a, vinvq), vzp))));
            int16x4_t hi = vqmovn_s32(vcvtq_s32_f32(vrndaq_f32(vaddq_f32(vmulq_f32(b, vinvq), vzp))));
            vst1_s8(dst + row * cols + c, vqmovn_s16(vcombine_s16(lo, hi)));
        }
    }
}
static void rk_run_preq(RK *r) {
    double t1 = now_ms();
    rknn_run(r->ctx, NULL);
    double t2 = now_ms();
    for (int i = 0; r->out_f[i]; i++) {
        if (r->oa[i].type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = half2f(p[j]);
        } else if (r->oa[i].type == RKNN_TENSOR_INT8) {
            float sc = qnt_scale(&r->oa[i]);
            int zp = (r->oa[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->oa[i].zp : 0;
            neon_dequant8((signed char *)r->omem[i]->virt_addr, r->out_f[i], (int)r->out_n[i], sc, zp);
        } else {
            memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
        }
    }
    g_quant_ms += 0;
    g_npu_ms += t2 - t1;
    g_dequant_ms += now_ms() - t2;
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

// scratch reused across all chunks & layers (no per-chunk malloc)
typedef struct {
    float *mqkv, *beta, *gcum, *decay, *qh, *kh, *vh, *eg, *inv_eg;
    float32x4_t *W;
    double tp[7];
} GdnScratch;
static int g_gdn_prof = 0;
static void gprof_add(GdnScratch *sc, int k, double dt) {
    #pragma omp critical
    sc->tp[k] += dt;
}
#define GPROF(k, dt) do { if (g_gdn_prof) gprof_add(sc, k, dt); } while (0)
static void gdn_scratch_init(GdnScratch *s) {
    s->mqkv = (float *)malloc(CH * QKV * sizeof(float));
    s->beta = (float *)malloc(CH * H * sizeof(float));
    s->gcum = (float *)malloc(CH * H * sizeof(float));
    s->eg = (float *)malloc(CH * H * sizeof(float));
    s->inv_eg = (float *)malloc(CH * H * sizeof(float));
    s->decay = (float *)malloc(CH * CH * H * sizeof(float));
    s->qh = (float *)malloc(H * CH * D * sizeof(float));
    s->kh = (float *)malloc(H * CH * D * sizeof(float));
    s->vh = (float *)malloc(H * CH * D * sizeof(float));
    s->W = (float32x4_t *)malloc((QKV / 4) * 4 * sizeof(float32x4_t));
    memset(s->tp, 0, sizeof(s->tp));
}

// GatedDeltaNet kernel (E5): persistent state + conv1d history + NEON dot products + eg/inv_eg
static void gdn_kernel(const float *qkv, const float *z, const float *b, const float *a,
                       const float *wc, const float *Alog, const float *dtb, const float *nw,
                       float *core, int rows, float *state, float *conv_hist, int prev_state,
                       GdnScratch *sc) {
    float *mqkv = sc->mqkv, *beta = sc->beta, *gcum = sc->gcum, *decay = sc->decay;
    float *eg = sc->eg, *inv_eg = sc->inv_eg;
    float *qh = sc->qh, *kh = sc->kh, *vh = sc->vh;
    float32x4_t *W = sc->W;
    // pre-transpose conv weights to NEON [c4*4 + tap] layout
    for (int c4 = 0; c4 < QKV / 4; c4++) {
        for (int k = 0; k < 4; k++) {
            float v[4] = {wc[(c4*4+0)*4+k], wc[(c4*4+1)*4+k],
                          wc[(c4*4+2)*4+k], wc[(c4*4+3)*4+k]};
            W[c4*4+k] = vld1q_f32(v);
        }
    }
    const float qscale = 1.0f / sqrtf((float)D);

    for (int cs = 0; cs < rows; cs += CH) {
        double tc0 = now_ms(), tc1, tc2, tc3, tc4, tc5, tc6, tc7;
        int cm = rows - cs < CH ? rows - cs : CH;
        const float *qkv_c = qkv + cs * QKV, *z_c = z + cs * HID;
        const float *b_c = b + cs * H, *a_c = a + cs * H;
        float *core_c = core + cs * HID;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < cm; t++) {
            float *out = mqkv + t * QKV;
            int r = cs + t;
            const float *x0 = (r >= 3) ? (qkv + (r - 3) * QKV) : (conv_hist + r * QKV);
            const float *x1 = (r >= 2) ? (qkv + (r - 2) * QKV) : (conv_hist + (r + 1) * QKV);
            const float *x2 = (r >= 1) ? (qkv + (r - 1) * QKV) : (conv_hist + 2 * QKV);
            const float *x3 = qkv + r * QKV;
            for (int c4 = 0; c4 < QKV / 4; c4++) {
                int c = c4 * 4;
                float32x4_t s = vmulq_f32(W[c4*4+3], vld1q_f32(x3 + c));
                if (x2) s = vfmaq_f32(s, W[c4*4+2], vld1q_f32(x2 + c));
                if (x1) s = vfmaq_f32(s, W[c4*4+1], vld1q_f32(x1 + c));
                if (x0) s = vfmaq_f32(s, W[c4*4+0], vld1q_f32(x0 + c));
                vst1q_f32(out + c, vsilu_fast(s));
            }
        }
        tc1 = now_ms(); GPROF(0, tc1 - tc0);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < H; h++) {
            double hp0 = now_ms(), hp1, hp2, hp3, hp4, hp5, hp6;
            float gacc = 0, negA = -expf(Alog[h]);
            for (int t = 0; t < cm; t++) {
                beta[t * H + h] = sigmoid(b_c[t * H + h]);
                gacc += negA * softplus(a_c[t * H + h] + dtb[h]);
                gcum[t * H + h] = gacc;
                eg[t * H + h] = fast_exp(gacc);
                for (int j = 0; j <= t; j++)
                    decay[(h*CH+t)*CH+j] = fast_exp(gacc - gcum[j*H+h]);
            }
            for (int t = 0; t < cm; t++) {
                const float *src = mqkv + t * QKV;
                float *qp = qh + (h*CH+t)*D, *kp = kh + (h*CH+t)*D, *vp = vh + (h*CH+t)*D;
                float32x4_t sq = vdupq_n_f32(0.0f), sk = vdupq_n_f32(0.0f);
                for (int d = 0; d < D; d += 4) {
                    float32x4_t qv = vld1q_f32(src + h*D + d);
                    float32x4_t kv = vld1q_f32(src + D*H + h*D + d);
                    vst1q_f32(qp + d, qv); vst1q_f32(kp + d, kv);
                    vst1q_f32(vp + d, vld1q_f32(src + 2*D*H + h*D + d));
                    sq = vfmaq_f32(sq, qv, qv); sk = vfmaq_f32(sk, kv, kv);
                }
                float rq = qscale / sqrtf(vaddvq_f32(sq) + EPS);
                float rk = 1.0f / sqrtf(vaddvq_f32(sk) + EPS);
                float32x4_t vrq = vdupq_n_f32(rq), vrk = vdupq_n_f32(rk);
                for (int d = 0; d < D; d += 4) {
                    vst1q_f32(qp + d, vmulq_f32(vld1q_f32(qp + d), vrq));
                    vst1q_f32(kp + d, vmulq_f32(vld1q_f32(kp + d), vrk));
                }
            }
            hp1 = now_ms(); GPROF(1, hp1 - hp0);
        }
        memset(core_c, 0, cm * HID * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < H; h++) {
            double hp0 = now_ms(), hp1, hp2, hp3, hp4;
            const float * __restrict__ qhh = qh + h*CH*D, *khh = kh + h*CH*D;
            float A[CH][CH]; for (int i=0;i<cm;i++) for(int j=0;j<cm;j++) A[i][j]=0;
            float kb[CH][D], vb[CH][D], vt[CH][D], QK[CH][CH];
            for (int i=0;i<cm;i++) {
                float bi = beta[i*H+h];
                for (int d=0;d<D;d++) { kb[i][d]=khh[i*D+d]*bi; vb[i][d]=vh[(h*CH+i)*D+d]*bi; }
            }
            for (int i=0;i<cm;i++) for(int j=0;j<=i;j++) {
                float32x4_t acc=vdupq_n_f32(0.0f);
                const float32x4_t *kbi=(const float32x4_t *)kb[i], *kj=(const float32x4_t *)(khh+j*D);
                for(int d=0;d<D/4;d++) acc=vfmaq_f32(acc,kbi[d],kj[d]);
                A[i][j]=(j<i)?(-vaddvq_f32(acc)*decay[(h*CH+i)*CH+j]):0.0f;
            }
            for (int i=1;i<cm;i++) for(int j=0;j<i;j++) {
                float s=0; for(int m=j;m<i;m++) s+=A[i][m]*A[m][j]; A[i][j]+=s;
            }
            for (int i=0;i<cm;i++) A[i][i]+=1.0f;
            for (int i=0;i<cm;i++) {
                float32x4_t *vti = (float32x4_t *)vt[i];
                for (int d=0;d<D/4;d++) vti[d]=vdupq_n_f32(0.0f);
                for (int j=0;j<=i;j++) {
                    float32x4_t av=vdupq_n_f32(A[i][j]);
                    float32x4_t *vbj=(float32x4_t *)vb[j];
                    for (int d=0;d<D/4;d++) vti[d]=vfmaq_f32(vti[d],av,vbj[d]);
                }
            }
            for (int i=0;i<cm;i++) {
                const float32x4_t *qp=(const float32x4_t *)(qhh+i*D);
                for(int j=0;j<=i;j++) {
                    const float32x4_t *kj=(const float32x4_t *)(khh+j*D);
                    float32x4_t acc=vdupq_n_f32(0.0f);
                    for(int e=0;e<D/4;e++) acc=vfmaq_f32(acc,qp[e],kj[e]);
                    QK[i][j]=vaddvq_f32(acc)*decay[(h*CH+i)*CH+j];
                }
                for(int j=i+1;j<cm;j++) QK[i][j]=0;
            }
            hp1 = now_ms(); GPROF(2, hp1 - hp0);
            if (state) {
                // exact cross-chunk delta-rule recurrence (torch_chunk_gated_delta_rule)
                float *S = state + h * D * D;
                float kcd[CH][D], vnew[CH][D];
                int zero_state = (prev_state == 0 && cs == 0);
                float (*vn)[D] = zero_state ? vt : vnew;
                if (!zero_state) {
                    // fused vnew + core_inter: one S read per i, two independent FMA chains
                    for (int i=0;i<cm;i++) {
                        float32x4_t *kcdi=(float32x4_t *)kcd[i];
                        for (int d=0;d<D/4;d++) kcdi[d]=vdupq_n_f32(0.0f);
                        for (int j=0;j<=i;j++) {
                            float av=A[i][j]*eg[j*H+h];
                            float32x4_t avv=vdupq_n_f32(av);
                            float32x4_t *kbj=(float32x4_t *)kb[j];
                            for (int d=0;d<D/4;d++) kcdi[d]=vfmaq_f32(kcdi[d],avv,kbj[d]);
                        }
                        float32x4_t *vpi=(float32x4_t *)vnew[i];
                        float32x4_t *coi=(float32x4_t *)(core_c+(i*H+h)*D);
                        float egi=eg[i*H+h];
                        for (int d=0;d<D/4;d++) { vpi[d]=vdupq_n_f32(0.0f); coi[d]=vdupq_n_f32(0.0f); }
                        for (int j=0;j<D;j++) {
                            float32x4_t kcdv=vdupq_n_f32(kcd[i][j]);
                            float32x4_t qegv=vdupq_n_f32(qhh[i*D+j]*egi);
                            const float32x4_t *Sj=(const float32x4_t *)(S+j*D);
                            for (int d=0;d<D/4;d++) {
                                vpi[d]=vfmaq_f32(vpi[d],kcdv,Sj[d]);
                                coi[d]=vfmaq_f32(coi[d],qegv,Sj[d]);
                            }
                        }
                        float32x4_t *vti=(float32x4_t *)vt[i];
                        for (int d=0;d<D/4;d++) vpi[d]=vsubq_f32(vti[d],vpi[d]);
                        for (int j=0;j<=i;j++) {
                            float32x4_t av=vdupq_n_f32(QK[i][j]);
                            float32x4_t *vnj=(float32x4_t *)vnew[j];
                            for (int d=0;d<D/4;d++) coi[d]=vfmaq_f32(coi[d],av,vnj[d]);
                        }
                    }
                } else {
                    for (int i=0;i<cm;i++) {
                        float32x4_t *coi=(float32x4_t *)(core_c+(i*H+h)*D);
                        for (int d=0;d<D/4;d++) coi[d]=vdupq_n_f32(0.0f);
                        for (int j=0;j<=i;j++) {
                            float32x4_t av=vdupq_n_f32(QK[i][j]);
                            float32x4_t *vtj=(float32x4_t *)vt[j];
                            for (int d=0;d<D/4;d++) coi[d]=vfmaq_f32(coi[d],av,vtj[d]);
                        }
                    }
                }
                hp2 = now_ms(); GPROF(3, hp2 - hp1); GPROF(4, 0);
                float glast=gcum[(cm-1)*H+h], ed=eg[(cm-1)*H+h];
                float kd[CH];
                for (int i=0;i<cm;i++) kd[i]=fast_exp(glast-gcum[i*H+h]);
                for (int a=0;a<D;a++) for (int d=0;d<D;d+=4) {
                    float32x4_t sv=vmulq_f32(vld1q_f32(S+a*D+d),vdupq_n_f32(ed));
                    for (int i=0;i<cm;i++) {
                        float32x4_t kv=vdupq_n_f32(khh[i*D+a]*kd[i]);
                        sv=vfmaq_f32(sv,kv,vld1q_f32(vn[i]+d));
                    }
                    vst1q_f32(S+a*D+d,sv);
                }
                hp4 = now_ms(); GPROF(5, hp4 - hp2);
            } else {
                for (int i=0;i<cm;i++) {
                    float *out = core_c + (i*H+h)*D;
                    float32x4_t *vout = (float32x4_t *)out;
                    for (int d=0;d<D/4;d++) vout[d]=vdupq_n_f32(0.0f);
                    for (int j=0;j<=i;j++) {
                        float32x4_t av=vdupq_n_f32(QK[i][j]);
                        float32x4_t *vtj=(float32x4_t *)vt[j];
                        for (int d=0;d<D/4;d++) vout[d]=vfmaq_f32(vout[d],av,vtj[d]);
                    }
                }
            }
        }
        if (g_dbg && g_cur_layer == 0) {
            char fn[640]; snprintf(fn, sizeof(fn), "%s/dbg_core_c%d.bin", g_dir, cs / CH);
            FILE *df = fopen(fn, "wb"); if (df) { fwrite(core_c, sizeof(float), cm * HID, df); fclose(df); }
        }
        tc7 = now_ms();
        #pragma omp parallel for schedule(static)
        for (int t=0;t<cm;t++) for (int h=0;h<H;h++) {
            float *cp = core_c+(t*H+h)*D; const float *zp = z_c+(t*H+h)*D;
            float var=0; for(int d=0;d<D;d++) var+=cp[d]*cp[d];
            float32x4_t r=vdupq_n_f32(1.0f/sqrtf(var/D+EPS));
            for(int d=0;d<D;d+=4) {
                float32x4_t c=vld1q_f32(cp+d), nwv=vld1q_f32(nw+d);
                vst1q_f32(cp+d, vmulq_f32(nwv, vmulq_f32(vmulq_f32(c,r), vsilu_fast(vld1q_f32(zp+d)))));
            }
        }
        GPROF(6, now_ms() - tc7);
    }
    int keep = rows < 3 ? rows : 3;
    memmove(conv_hist, conv_hist + keep * QKV, (3 - keep) * QKV * sizeof(float));
    memcpy(conv_hist + (3 - keep) * QKV, qkv + (rows - keep) * QKV, keep * QKV * sizeof(float));
}

// full attention kernel: q_proj[rows,4096], k_proj[rows,512], v_proj[rows,512] -> ao[rows,2048]
static void full_attn_kernel(const float *qp, const float *kp, const float *vp,
                             const float *wq, const float *wk,
                             const float *cos_t, const float *sin_t, float *ao, int rows,
                             float *k_cache, float *v_cache, int *kv_len, int pos_offset) {
    float *q = (float *)malloc(rows * HQ * HD * sizeof(float));
    float *k = (float *)malloc(rows * HKV * HD * sizeof(float));
    float *v = (float *)malloc(rows * HKV * HD * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        const float *ct = cos_t + (pos_offset + t) * ROT, *st = sin_t + (pos_offset + t) * ROT;
        for (int h = 0; h < HQ; h++) {
            float *dst = q + (t * HQ + h) * HD;
            const float *src = qp + t * QDIM + h * (HD * 2);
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
            memcpy(k_cache + ((*kv_len + t) * HKV + h) * HD, dst, HD * sizeof(float));
            memcpy(v_cache + ((*kv_len + t) * HKV + h) * HD, vp + t * KVDIM + h * HD, HD * sizeof(float));
        }
    }
    int hist = *kv_len, total = hist + rows;
    const float scale = 1.0f / sqrtf((float)HD);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < HQ; h++) {
        int kh = h / (HQ / HKV);
        float scores[MAXSEQ + 8];
        for (int i = 0; i < rows; i++) {
            const float *qi = q + (i * HQ + h) * HD;
            int lim = hist + i;  // last allowed key index (causal)
            for (int j = 0; j <= lim; j++) {
                const float32x4_t *kj = (const float32x4_t *)(k_cache + (j * HKV + kh) * HD);
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (int d = 0; d < HD / 4; d++) acc = vfmaq_f32(acc, ((const float32x4_t *)qi)[d], kj[d]);
                scores[j] = vaddvq_f32(acc) * scale;
            }
            float mx = scores[0]; for (int j = 1; j <= lim; j++) if (scores[j] > mx) mx = scores[j];
            for (int j = lim + 1; j < ((lim + 4) & ~3); j++) scores[j] = -1e30f;
            float sum = 0;
            for (int j = 0; j <= lim; j += 4) {
                float32x4_t sc = vld1q_f32(scores + j);
                float32x4_t ex = vexp2_fast(vmulq_f32(vsubq_f32(sc, vdupq_n_f32(mx)), vdupq_n_f32(1.4426950408889634f)));
                vst1q_f32(scores + j, ex);
                sum += vaddvq_f32(ex);
            }
            float32x4_t *out = (float32x4_t *)(ao + (i * HQ + h) * HD);
            for (int d = 0; d < HD / 4; d++) out[d] = vdupq_n_f32(0.0f);
            for (int j = 0; j <= lim; j++) {
                float32x4_t pv = vdupq_n_f32(scores[j] / sum);
                const float32x4_t *vj = (const float32x4_t *)(v_cache + (j * HKV + kh) * HD);
                for (int d = 0; d < HD / 4; d++) out[d] = vfmaq_f32(out[d], pv, vj[d]);
            }
        }
    }
    *kv_len = total;
    free(q); free(k); free(v);
}

typedef struct {
    RK qkv, o, mu, md;
    RK *qkv2, *o2, *mu2, *md2;  // second independent RKNN context set for dual-stream
    float *w_in, *w_post, *w_gdn_norm, *w_Alog, *w_dtb, *w_conv, *w_qnorm, *w_knorm;
    int full;
} Layer;

// E4b.2: persistent inference session state
typedef struct {
    float *gdn_state[NL];   // linear layers: [H][D][D]
    float *conv_hist[NL];   // linear layers: last 3 qkv rows [3][QKV]
    float *k_cache[NL], *v_cache[NL];  // full layers: [MAXSEQ][HKV][HD]
    int kv_len[NL], has_state[NL];
    GdnScratch sc;
} Session;

static void session_init(Session *s) {
    memset(s, 0, sizeof(*s));
    gdn_scratch_init(&s->sc);
    for (int i = 0; i < NL; i++) {
        if (i % 4 == 3) {
            s->k_cache[i] = (float *)calloc(MAXSEQ * HKV * HD, sizeof(float));
            s->v_cache[i] = (float *)calloc(MAXSEQ * HKV * HD, sizeof(float));
        } else {
            s->gdn_state[i] = (float *)calloc(H * D * D, sizeof(float));
            s->conv_hist[i] = (float *)calloc(3 * QKV, sizeof(float));
        }
    }
}
static void session_reset(Session *s) {
    for (int i = 0; i < NL; i++) {
        if (i % 4 == 3) {
            memset(s->k_cache[i], 0, MAXSEQ * HKV * HD * sizeof(float));
            memset(s->v_cache[i], 0, MAXSEQ * HKV * HD * sizeof(float));
            s->kv_len[i] = 0;
        } else {
            memset(s->gdn_state[i], 0, H * D * D * sizeof(float));
            memset(s->conv_hist[i], 0, 3 * QKV * sizeof(float));
            s->has_state[i] = 0;
        }
    }
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// pure compute for one chunk; no file I/O, no cosine, no dump
static void forward_chunk(Layer *L, Session *S, const float *x_in, float *h, float *x1,
                          float *h2, float *act, float *ao, float *ao_g,
                          float *x_buf, float *x_alt,
                          float *w_final, const float *cos_t, const float *sin_t,
                          int off, int M, int active, int lazy, int sid, double stage[10],
                          const float * const *refs, double *sum_cos, float *e6_out) {
    size_t lin_qkv[4] = {(size_t)M*16, (size_t)M*16, (size_t)M*QKV, (size_t)M*HID};
    size_t full_qkv[3] = {(size_t)M*QDIM, (size_t)M*KVDIM, (size_t)M*KVDIM};
    size_t mu_out[2] = {(size_t)M*FFN, (size_t)M*FFN};
    size_t o_out[1] = {(size_t)M*HID};
    float *xc = x_buf, *xn = x_alt;
    memset(xc, 0, M * HID * sizeof(float));
    memcpy(xc, x_in, active * HID * sizeof(float));
    int depth = getenv("E4B_DEPTH") ? atoi(getenv("E4B_DEPTH")) : NL;
    if (depth < 1 || depth > NL) depth = NL;
    for (int i = 0; i < depth; i++) {
        g_cur_layer = i;
        if(e6_out){ if(i==0) memcpy(e6_out, xc, HID*sizeof(float));
                    else if(i==16) memcpy(e6_out+HID, xc, HID*sizeof(float));
                    else if(i==23) memcpy(e6_out+2*HID, xc, HID*sizeof(float)); }
        char tag[32], n[64]; snprintf(tag, sizeof(tag), "L%02d_", i);
        if (lazy) {
            snprintf(n, sizeof(n), "%sqkv", tag);
            if (rk_load(&L[i].qkv, RKNN(n), M*HID, L[i].full ? full_qkv : lin_qkv, L[i].full ? 3 : 4)) exit(1);
            snprintf(n, sizeof(n), "%so", tag);
            if (rk_load(&L[i].o, RKNN(n), M*HID, o_out, 1)) exit(1);
            snprintf(n, sizeof(n), "%smlp_up", tag);
            if (rk_load(&L[i].mu, RKNN(n), M*HID, mu_out, 2)) exit(1);
            snprintf(n, sizeof(n), "%smlp_down", tag);
            if (rk_load(&L[i].md, RKNN(n), M*FFN, o_out, 1)) exit(1);
        }
        double t0 = now_ms(), ta, tb, tc, td, te, tf, tg;
        if (sid >= 0 && getenv("E4B_TRACE")) { printf("S%d L%02d\n", sid, i); fflush(stdout); }
        RK *rqkv = (sid == 1) ? L[i].qkv2 : &L[i].qkv;
        RK *ro   = (sid == 1) ? L[i].o2   : &L[i].o;
        RK *rmu  = (sid == 1) ? L[i].mu2  : &L[i].mu;
        RK *rmd  = (sid == 1) ? L[i].md2  : &L[i].md;
        int qkv_fused = (rqkv->ia.type == RKNN_TENSOR_INT8) && !getenv("E4B_NOFUSE");
        int mu_fused = (rmu->ia.type == RKNN_TENSOR_INT8) && !getenv("E4B_NOFUSE");
        if (qkv_fused) { pthread_mutex_lock(&g_npu_mu); rmsnorm_quant8(xc, L[i].w_in, rqkv, active, HID); rk_run_preq(rqkv); pthread_mutex_unlock(&g_npu_mu); ta = now_ms(); }
        else { rmsnorm(xc, L[i].w_in, h, active, HID); ta = now_ms(); rk_run(rqkv, h); }
        tb = now_ms();
        if (L[i].full) {
            full_attn_kernel(rqkv->out_f[0], rqkv->out_f[1], rqkv->out_f[2],
                             L[i].w_qnorm, L[i].w_knorm, cos_t, sin_t, ao, active,
                             S->k_cache[i], S->v_cache[i], &S->kv_len[i], off);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < active; t++) {
                for (int hh = 0; hh < HQ; hh++) {
                    const float *g = rqkv->out_f[0] + t * QDIM + hh * (HD * 2) + HD;
                    float *dst = ao_g + t * HID + hh * HD;
                    const float *src = ao + t * HID + hh * HD;
                    for (int d = 0; d < HD; d += 4)
                        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), vsigmoid_fast(vld1q_f32(g + d))));
                }
            }
            tc = now_ms();
            rk_run(ro, ao_g);
        } else {
            gdn_kernel(rqkv->out_f[2], rqkv->out_f[3], rqkv->out_f[1], rqkv->out_f[0],
                       L[i].w_conv, L[i].w_Alog, L[i].w_dtb, L[i].w_gdn_norm, ao, active,
                       S->gdn_state[i], S->conv_hist[i], S->has_state[i], &S->sc);
            S->has_state[i] = 1;
            tc = now_ms();
            rk_run(ro, ao);
        }
        td = now_ms();
        for (int j = 0; j < active*HID; j++) x1[j] = xc[j] + ro->out_f[0][j];
        if (mu_fused) { pthread_mutex_lock(&g_npu_mu); rmsnorm_quant8(x1, L[i].w_post, rmu, active, HID); rk_run_preq(rmu); pthread_mutex_unlock(&g_npu_mu); te = now_ms(); }
        else { rmsnorm(x1, L[i].w_post, h2, active, HID); te = now_ms(); rk_run(rmu, h2); }
        tf = now_ms();
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < active*FFN; j += 4)
            vst1q_f32(act + j, vmulq_f32(vsilu_fast(vld1q_f32(rmu->out_f[0] + j)),
                                         vld1q_f32(rmu->out_f[1] + j)));
        tg = now_ms();
        rk_run(rmd, act);
        double th = now_ms();  // corrected: before any reference I/O
        for (int j = 0; j < active*HID; j++) xn[j] = x1[j] + rmd->out_f[0][j];
        if (refs) *sum_cos += cosine(xn, refs[i] + off * HID, active * HID);
        if (stage) {
            stage[0] += ta - t0; stage[1] += tb - ta; stage[2] += tc - tb;
            stage[3] += td - tc; stage[4] += te - td; stage[5] += tf - te;
            stage[6] += tg - tf; stage[7] += th - tg;
            stage[L[i].full ? 9 : 8] += tc - tb;
        }
        if (lazy) {
            rknn_destroy(L[i].qkv.ctx); rknn_destroy(L[i].o.ctx);
            rknn_destroy(L[i].mu.ctx); rknn_destroy(L[i].md.ctx);
        }
        float *tmp = xc; xc = xn; xn = tmp;
    }
    memcpy(x_buf, xc, active * HID * sizeof(float));
    rmsnorm(xc, w_final, h, active, HID);
}

// P2: dual-stream interleaving — two independent sequences, shared RKNN contexts
// guarded by g_npu_mu so CPU kernels of one stream overlap NPU calls of the other.
typedef struct {
    Layer *L; Session *S; const float *x_in;
    float *h, *x1, *h2, *act, *ao, *ao_g, *x_buf, *x_alt;
    float *w_final; const float *cos_t, *sin_t;
    int off, M, lazy, sid;
} DualArg;
static void *dual_worker(void *p) {
    DualArg *a = (DualArg *)p;
    forward_chunk(a->L, a->S, a->x_in, a->h, a->x1, a->h2, a->act, a->ao, a->ao_g,
                  a->x_buf, a->x_alt, a->w_final, a->cos_t, a->sin_t,
                  a->off, a->M, a->M, a->lazy, a->sid, NULL, NULL, NULL, NULL);
    return NULL;
}

#ifndef E4B_NO_MAIN
int main(int argc, char **argv) {
    // RK3588 = 4x A76 + 4x A55; default to 4 big cores unless overridden.
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    // usage: e4b_model <dir> [verify|bench|profile|dual] [chunk_M] [total_tokens] [lazy]
    if (argc < 2) { printf("usage: %s <dir> [verify|bench|profile] [M] [total] [lazy]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    const char *mode = (argc > 2) ? argv[2] : "verify";
    int M = (argc > 3) ? atoi(argv[3]) : 64;
    int total = (argc > 4) ? atoi(argv[4]) : M;
    int lazy = (argc > 5 && strcmp(argv[5], "lazy") == 0);
    if (strcmp(mode, "bench") == 0) g_mode = 1;
    else if (strcmp(mode, "profile") == 0) g_mode = 2;
    else if (strcmp(mode, "dual") == 0) g_mode = 3;
    else g_mode = 0;
    if (total < M || total % M != 0 || total > MAXSEQ) { printf("bad M/total\n"); return 1; }
    g_dbg = (getenv("E4B_DBG") != NULL);
    g_core0 = (getenv("E4B_CORE0") != NULL);
    g_gdn_prof = (getenv("E4B_GDN_PROF") != NULL);
    if (getenv("E4B_QTEST")) {
        int f = quant_selftest();
        printf("QUANT-REGRESSION %s (mismatches=%d/395)\n", f ? "FAIL" : "PASS", f);
        return f ? 1 : 0;
    }
    g_dir = dir;

    float inv_freq[ROT / 2];
    for (int i = 0; i < ROT / 2; i++) inv_freq[i] = 1.0f / powf(1e7f, (float)(2 * i) / (float)ROT);
    float *cos_t = (float *)malloc(total * ROT * sizeof(float));
    float *sin_t = (float *)malloc(total * ROT * sizeof(float));
    for (int t = 0; t < total; t++) for (int i = 0; i < ROT; i++) {
        float f = (float)t * inv_freq[i % (ROT / 2)];
        cos_t[t * ROT + i] = cosf(f); sin_t[t * ROT + i] = sinf(f);
    }

    Layer L[NL]; memset(L, 0, sizeof(L));
    size_t lin_qkv[4] = {(size_t)M*16, (size_t)M*16, (size_t)M*QKV, (size_t)M*HID};
    size_t full_qkv[3] = {(size_t)M*QDIM, (size_t)M*KVDIM, (size_t)M*KVDIM};
    size_t mu_out[2] = {(size_t)M*FFN, (size_t)M*FFN};
    size_t o_out[1] = {(size_t)M*HID};
    for (int i = 0; i < NL; i++) {
        char tag[32]; snprintf(tag, sizeof(tag), "L%02d_", i);
        L[i].full = (i % 4 == 3);
        char n[64];
        snprintf(n, sizeof(n), "%sw_in_ln", tag); L[i].w_in = load_f32(dir, n, HID);
        snprintf(n, sizeof(n), "%sw_post_ln", tag); L[i].w_post = load_f32(dir, n, HID);
        if (L[i].full) {
            snprintf(n, sizeof(n), "%sw_q_norm", tag); L[i].w_qnorm = load_f32(dir, n, HD);
            snprintf(n, sizeof(n), "%sw_k_norm", tag); L[i].w_knorm = load_f32(dir, n, HD);
        } else {
            snprintf(n, sizeof(n), "%sw_gdn_norm", tag); L[i].w_gdn_norm = load_f32(dir, n, D);
            snprintf(n, sizeof(n), "%sw_A_log", tag); L[i].w_Alog = load_f32(dir, n, H);
            snprintf(n, sizeof(n), "%sw_dt_bias", tag); L[i].w_dtb = load_f32(dir, n, H);
            snprintf(n, sizeof(n), "%sw_conv1d", tag); L[i].w_conv = load_f32(dir, n, QKV*4);
        }
        if (!lazy) {
            snprintf(n, sizeof(n), "%sqkv", tag);
            if (rk_load(&L[i].qkv, RKNN(n), M*HID,
                        L[i].full ? full_qkv : lin_qkv, L[i].full ? 3 : 4)) return 1;
            snprintf(n, sizeof(n), "%so", tag);
            if (rk_load(&L[i].o, RKNN(n), M*HID, o_out, 1)) return 1;
            snprintf(n, sizeof(n), "%smlp_up", tag);
            if (rk_load(&L[i].mu, RKNN(n), M*HID, mu_out, 2)) return 1;
            snprintf(n, sizeof(n), "%smlp_down", tag);
            if (rk_load(&L[i].md, RKNN(n), M*FFN, o_out, 1)) return 1;
            if (g_mode == 3) {
                // second independent RKNN context set for dual-stream
                L[i].qkv2 = (RK *)calloc(1, sizeof(RK));
                L[i].o2 = (RK *)calloc(1, sizeof(RK));
                L[i].mu2 = (RK *)calloc(1, sizeof(RK));
                L[i].md2 = (RK *)calloc(1, sizeof(RK));
                snprintf(n, sizeof(n), "%sqkv", tag);
                if (rk_load(L[i].qkv2, RKNN(n), M*HID, L[i].full ? full_qkv : lin_qkv, L[i].full ? 3 : 4)) return 1;
                snprintf(n, sizeof(n), "%so", tag);
                if (rk_load(L[i].o2, RKNN(n), M*HID, o_out, 1)) return 1;
                snprintf(n, sizeof(n), "%smlp_up", tag);
                if (rk_load(L[i].mu2, RKNN(n), M*HID, mu_out, 2)) return 1;
                snprintf(n, sizeof(n), "%smlp_down", tag);
                if (rk_load(L[i].md2, RKNN(n), M*FFN, o_out, 1)) return 1;
            }
        }
    }
    printf("LOADED 24 layers (M=%d total=%d mode=%s%s)\n", M, total, mode,
           g_mode == 3 ? " + 2nd RKNN context set" : ""); fflush(stdout);
    int has_lm = getenv("E4B_NOLM") ? 0 : lm_head_load(dir, M);
    if (has_lm > 0) printf("LOADED LM HEAD (32 shards, vocab=%d)\n", VOCAB);
    else if (has_lm < 0) printf("LM HEAD LOAD FAILED\n");
    fflush(stdout);

    float *in_all = load_f32(dir, "in_x", total * HID);
    float *w_final = load_f32(dir, "w_final_norm", HID);
    float *ref_final = (g_mode == 0 || g_mode == 3) ? load_f32(dir, "ref_final", total * HID) : NULL;
    float *refs[NL]; memset(refs, 0, sizeof(refs));
    if (g_mode == 0) {
        char n[64];
        for (int i = 0; i < NL; i++) { snprintf(n, sizeof(n), "L%02d_ref_out", i); refs[i] = load_f32(dir, n, total * HID); }
    }
    Session S; session_init(&S);
    float *h = (float *)malloc(M*HID*sizeof(float)), *x1 = (float *)malloc(M*HID*sizeof(float));
    float *h2 = (float *)malloc(M*HID*sizeof(float)), *act = (float *)malloc(M*FFN*sizeof(float));
    float *ao = (float *)malloc(M*HID*sizeof(float)), *ao_g = (float *)malloc(M*HID*sizeof(float));
    float *x_buf = (float *)malloc(M*HID*sizeof(float));
    float *x_alt = (float *)malloc(M*HID*sizeof(float));

    if (g_mode == 0) {
        // verify: pure compute timed separately from reference cosine
        session_reset(&S);
        double compute_ms = 0, sum_cos = 0;
        for (int off = 0; off < total; off += M) {
            double t0 = now_ms();
            forward_chunk(L, &S, in_all + off*HID, h, x1, h2, act, ao, ao_g, x_buf, x_alt,
                          w_final, cos_t, sin_t, off, M, M, lazy, 0, NULL, refs, &sum_cos, NULL);
            compute_ms += now_ms() - t0;
            double cfin = cosine(h, ref_final + off*HID, M*HID);
            printf("VERIFY off=%3d cos_final=%.6f\n", off, cfin); fflush(stdout);
        }
        dump_f32(dir, "out_final", h, M*HID);
        printf("E5 VERIFY RESULT: avg_cos=%.6f compute=%.1f ms  tok/s=%.1f\n",
               sum_cos / (NL * (total / M)), compute_ms, total / (compute_ms / 1000.0));
        double lm_ms = lm_head_run(dir, h, M, 1);
        if (has_lm > 0) printf("E5 E2E (24L+LMHEAD): %.1f ms  tok/s=%.1f\n",
                               compute_ms + lm_ms, M / ((compute_ms + lm_ms) / 1000.0));
        if (getenv("E4B_STATE_SAVE")) {
            const char *sd = getenv("E4B_STATE_SAVE");
            char p[640], n[64];
            snprintf(p, sizeof(p), "%s/state_pos.bin", sd);
            FILE *fp = fopen(p, "wb");
            if (fp) { int32_t v = total; fwrite(&v, sizeof(v), 1, fp); fclose(fp); }
            for (int i = 0; i < NL; i++) {
                snprintf(n, sizeof(n), "L%02d", i);
                if (L[i].full) {
                    char k[96], v[96], l[96];
                    snprintf(k, sizeof(k), "k_cache_%s", n);
                    snprintf(v, sizeof(v), "v_cache_%s", n);
                    snprintf(l, sizeof(l), "kv_len_%s", n);
                    dump_f32(sd, k, S.k_cache[i], (size_t)S.kv_len[i] * HKV * HD);
                    dump_f32(sd, v, S.v_cache[i], (size_t)S.kv_len[i] * HKV * HD);
                    snprintf(p, sizeof(p), "%s/%s.bin", sd, l);
                    fp = fopen(p, "wb");
                    if (fp) { fwrite(&S.kv_len[i], sizeof(int32_t), 1, fp); fclose(fp); }
                } else {
                    char g[96], c[96];
                    snprintf(g, sizeof(g), "gdn_state_%s", n);
                    snprintf(c, sizeof(c), "conv_hist_%s", n);
                    dump_f32(sd, g, S.gdn_state[i], H * D * D);
                    dump_f32(sd, c, S.conv_hist[i], 3 * QKV);
                }
            }
            printf("E4B STATE SAVED pos=%d dir=%s\n", total, sd);
        }
        fflush(stdout);
    } else if (g_mode == 3) {
        // P2: two independent sequences, shared RKNN contexts with CPU/NPU overlap
        Session S2; session_init(&S2);
        float *hB = (float *)malloc(M*HID*sizeof(float)), *x1B = (float *)malloc(M*HID*sizeof(float));
        float *h2B = (float *)malloc(M*HID*sizeof(float)), *actB = (float *)malloc(M*FFN*sizeof(float));
        float *aoB = (float *)malloc(M*HID*sizeof(float)), *ao_gB = (float *)malloc(M*HID*sizeof(float));
        float *x_bufB = (float *)malloc(M*HID*sizeof(float)), *x_altB = (float *)malloc(M*HID*sizeof(float));
        const int NRUN = 3;
        double times[NRUN];
        for (int run = -1; run < NRUN; run++) {
            session_reset(&S); session_reset(&S2);
            DualArg da = {L,&S,in_all,h,x1,h2,act,ao,ao_g,x_buf,x_alt,w_final,cos_t,sin_t,0,M,lazy,0};
            DualArg db = {L,&S2,in_all,hB,x1B,h2B,actB,aoB,ao_gB,x_bufB,x_altB,w_final,cos_t,sin_t,0,M,lazy,1};
            pthread_t ta, tb;
            double t0 = now_ms();
            if (getenv("E4B_DUAL_SEQ")) {
                dual_worker(&da); dual_worker(&db);
            } else {
                pthread_create(&ta, NULL, dual_worker, &da);
                pthread_create(&tb, NULL, dual_worker, &db);
                pthread_join(ta, NULL); pthread_join(tb, NULL);
            }
            double dt = now_ms() - t0;
            if (run >= 0) times[run] = dt;
            else printf("E5 DUAL warmup=%.1f ms  cosA=%.6f cosB=%.6f\n", dt,
                        cosine(h, ref_final, M*HID), cosine(hB, ref_final, M*HID));
        }
        qsort(times, NRUN, sizeof(double), cmp_double);
        double med = times[NRUN / 2];
        printf("E5 DUAL RESULT: 2x%d token median=%.1f ms  per_seq=%.1f ms  24L tok/s=%.1f\n",
               M, med, med / 2, (2.0 * M) / (med / 1000.0));
        double lm_a = lm_head_run(dir, h, M, 0), lm_b = lm_head_run(dir, hB, M, 0);
        printf("E5 DUAL E2E: 24L=%.1f + LMHEAD=%.1f => %.1f ms / %d token = %.1f tok/s\n",
               med, lm_a + lm_b, med + lm_a + lm_b, 2 * M,
               (2.0 * M) / ((med + lm_a + lm_b) / 1000.0));
        fflush(stdout);
    } else {
        // bench / profile: warmup then repeat, report median & P95
        const int NRUN = 3;
        double times[NRUN], stage[10] = {0};
        for (int run = -1; run < NRUN; run++) {
            session_reset(&S);
            g_quant_ms = g_npu_ms = g_dequant_ms = 0;
            double t0 = now_ms();
            for (int off = 0; off < total; off += M)
                forward_chunk(L, &S, in_all + off*HID, h, x1, h2, act, ao, ao_g, x_buf, x_alt,
                              w_final, cos_t, sin_t, off, M, M, lazy, 0,
                              (g_mode == 2 && run >= 0) ? stage : NULL, NULL, NULL, NULL);
            double dt = now_ms() - t0;
            if (g_mode == 2) printf("PROFILE RUN %2d dt=%.1f quant=%.1f npu=%.1f dequant=%.1f\n",
                                    run, dt, g_quant_ms, g_npu_ms, g_dequant_ms);
            if (run >= 0) times[run] = dt;
            else { g_quant_ms = g_npu_ms = g_dequant_ms = 0; }
        }
        qsort(times, NRUN, sizeof(double), cmp_double);
        double med = times[NRUN / 2], p95 = times[NRUN - 1];
        printf("E5 %s RESULT: chunk=%d total=%d median=%.1f ms p95=%.1f ms  tok/s=%.1f  "
               "quant=%.1f npu=%.1f dequant=%.1f (per run avg)\n",
               g_mode == 2 ? "PROFILE" : "BENCH", M, total, med, p95, total / (med / 1000.0),
               g_quant_ms, g_npu_ms, g_dequant_ms);
        if (g_mode == 2) {
            const char *sn[] = {"rmsnorm_in", "qkv_npu", "attn_kernel", "o_npu",
                                "add+rmsnorm_post", "mlp_up_npu", "silu_mul", "mlp_down_npu"};
            double div = NRUN * NL * (total / M);
            printf("PROFILE STAGES (ms/layer/run avg):");
            for (int k = 0; k < 8; k++) printf(" %s=%.3f", sn[k], stage[k] / div);
            printf("\nPROFILE KERNELS (ms/layer/run avg): gdn=%.3f (18 layers) full_sdpa=%.3f (6 layers)\n",
                   stage[8] / (NRUN * 18 * (total / M)), stage[9] / (NRUN * 6 * (total / M)));
        }
        double lm_ms = lm_head_run(dir, h, M, 0);
        if (has_lm > 0) printf("E5 LMHEAD latency=%.1f ms  E2E(24L+LMHEAD)=%.1f ms  tok/s=%.1f\n",
                               lm_ms, med + lm_ms, total / ((med + lm_ms) / 1000.0));
        fflush(stdout);
    }
    if (g_gdn_prof) {
        double div = 18.0 * (total / M);
        printf("GDN-PROF (ms/layer/4chunks): conv=%.2f prep=%.2f chunk=%.2f vnew=%.2f core=%.2f Snew=%.2f norm=%.2f\n",
               S.sc.tp[0]/div, S.sc.tp[1]/div, S.sc.tp[2]/div,
               S.sc.tp[3]/div, S.sc.tp[4]/div, S.sc.tp[5]/div, S.sc.tp[6]/div);
        fflush(stdout);
    }
    return 0;
}
#endif // E4B_NO_MAIN

/* ============================================================================
 * E10 library API: batched M=64 prefill for Thinker, state saved in E7.1 format
 * for handoff to M=1 decode (e5_load_state).
 * ============================================================================ */
#ifdef E10_LIB
#ifndef E10M
#define E10M 64
#endif
static Layer E10L[NL];
static Session E10S;
static float *E10cos_t, *E10sin_t, *E10w_final;
static float *E10h, *E10x1, *E10h2, *E10act, *E10ao, *E10ao_g, *E10x_buf, *E10x_alt;
static int E10_ready = 0, E10_pos = 0;

int e4b_init(const char *dir, int core0){
    g_dir = dir; g_core0 = core0; g_mode = 1;
    float inv_freq[ROT/2];
    for(int i=0;i<ROT/2;i++) inv_freq[i]=1.0f/powf(1e7f,(float)(2*i)/(float)ROT);
    E10cos_t=(float*)malloc(MAXSEQ*ROT*sizeof(float));
    E10sin_t=(float*)malloc(MAXSEQ*ROT*sizeof(float));
    for(int t=0;t<MAXSEQ;t++) for(int i=0;i<ROT;i++){
        float f=(float)t*inv_freq[i%(ROT/2)];
        E10cos_t[t*ROT+i]=cosf(f); E10sin_t[t*ROT+i]=sinf(f);
    }
    size_t lin_qkv[4]={(size_t)E10M*16,(size_t)E10M*16,(size_t)E10M*QKV,(size_t)E10M*HID};
    size_t full_qkv[3]={(size_t)E10M*QDIM,(size_t)E10M*KVDIM,(size_t)E10M*KVDIM};
    size_t mu_out[2]={(size_t)E10M*FFN,(size_t)E10M*FFN};
    size_t o_out[1]={(size_t)E10M*HID};
    for(int i=0;i<NL;i++){
        char tag[32],n[64]; snprintf(tag,sizeof(tag),"L%02d_",i);
        memset(&E10L[i],0,sizeof(E10L[i]));
        E10L[i].full=(i%4==3);
        snprintf(n,sizeof(n),"%sw_in_ln",tag); E10L[i].w_in=load_f32(dir,n,HID);
        snprintf(n,sizeof(n),"%sw_post_ln",tag); E10L[i].w_post=load_f32(dir,n,HID);
        if(E10L[i].full){
            snprintf(n,sizeof(n),"%sw_q_norm",tag); E10L[i].w_qnorm=load_f32(dir,n,HD);
            snprintf(n,sizeof(n),"%sw_k_norm",tag); E10L[i].w_knorm=load_f32(dir,n,HD);
        }else{
            snprintf(n,sizeof(n),"%sw_gdn_norm",tag); E10L[i].w_gdn_norm=load_f32(dir,n,D);
            snprintf(n,sizeof(n),"%sw_A_log",tag); E10L[i].w_Alog=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"%sw_dt_bias",tag); E10L[i].w_dtb=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"%sw_conv1d",tag); E10L[i].w_conv=load_f32(dir,n,QKV*4);
        }
        snprintf(n,sizeof(n),"%sqkv",tag);
        if(rk_load(&E10L[i].qkv,RKNN(n),E10M*HID,E10L[i].full?full_qkv:lin_qkv,E10L[i].full?3:4))return 1;
        snprintf(n,sizeof(n),"%so",tag);
        if(rk_load(&E10L[i].o,RKNN(n),E10M*HID,o_out,1))return 1;
        snprintf(n,sizeof(n),"%smlp_up",tag);
        if(rk_load(&E10L[i].mu,RKNN(n),E10M*HID,mu_out,2))return 1;
        snprintf(n,sizeof(n),"%smlp_down",tag);
        if(rk_load(&E10L[i].md,RKNN(n),E10M*FFN,o_out,1))return 1;
    }
    E10w_final=load_f32(dir,"w_final_norm",HID);
    session_init(&E10S);
    E10h=(float*)malloc(E10M*HID*sizeof(float)); E10x1=(float*)malloc(E10M*HID*sizeof(float));
    E10h2=(float*)malloc(E10M*HID*sizeof(float)); E10act=(float*)malloc(E10M*FFN*sizeof(float));
    E10ao=(float*)malloc(E10M*HID*sizeof(float)); E10ao_g=(float*)malloc(E10M*HID*sizeof(float));
    E10x_buf=(float*)malloc(E10M*HID*sizeof(float)); E10x_alt=(float*)malloc(E10M*HID*sizeof(float));
    if(!getenv("E4B_NO_LMHEAD")){
        int lr=lm_head_load(dir,1);
        if(lr<0){printf("E10 LMHEAD LOAD FAIL\n");return 1;}
        printf("E10 LMHEAD loaded=%d\n",lr); fflush(stdout);
    }
    E10_ready=1;
    printf("E10 PREFILL READY M=%d core0=%d\n",E10M,core0); fflush(stdout);
    return 0;
}

/* Run ntok tokens in M=64 chunks; x_in has ntok*HID floats.
 * Returns ms; state stays in E10S for e4b_save_state(). */
double e4b_prefill(const float *x_in, int ntok){
    double t0=now_ms();
    session_reset(&E10S);
    E10_pos=0;
    for(int off=0;off<ntok;off+=E10M){
        int m = (ntok-off < E10M) ? (ntok-off) : E10M;
        float pad[E10M*HID]; memset(pad,0,sizeof(pad));
        memcpy(pad,x_in+(size_t)off*HID,(size_t)m*HID*sizeof(float));
        forward_chunk(E10L,&E10S,pad,E10h,E10x1,E10h2,E10act,E10ao,E10ao_g,
                      E10x_buf,E10x_alt,E10w_final,E10cos_t,E10sin_t,off,E10M,m,0,0,
                      NULL,NULL,NULL,NULL);
        E10_pos=off+m;
    }
    return now_ms()-t0;
}

/* One auto-regressive token using the SAME M-weight subgraphs (active=1 CPU path).
 * out_hidden receives [L0,L16,L23] hidden states (3*HID) for Talker when non-NULL. */
int e4b_step_one(const float *x, float *out_hidden, int *out_tok){
    int off=E10_pos;
    forward_chunk(E10L,&E10S,x,E10h,E10x1,E10h2,E10act,E10ao,E10ao_g,
                  E10x_buf,E10x_alt,E10w_final,E10cos_t,E10sin_t,off,E10M,1,0,0,
                  NULL,NULL,NULL,out_hidden);
    E10_pos++;
    int best=-1; float bv=-1e30f;
    if(g_lm){
        float alpha = getenv("E10_LM_ALPHA") ? atof(getenv("E10_LM_ALPHA")) : 0.5f;
        float ha[HID]; for(int d=0;d<HID;d++) ha[d]=E10h[d]*alpha;
        for(int k=0;k<LMHEAD_SPLIT;k++){
            RK *r=&g_lm[k];
            float sc=qnt_scale(&r->ia);
            int zp=(r->ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->ia.zp:0;
            if(r->ia.type==RKNN_TENSOR_INT8) neon_quant8(ha,(signed char*)r->imem->virt_addr,(int)r->isz,sc,zp);
            else if(r->ia.type==RKNN_TENSOR_FLOAT16){unsigned short*p=(unsigned short*)r->imem->virt_addr;
                for(size_t i=0;i<r->isz/2;i++) p[i]=f2half(ha[i]);}
            else memcpy(r->imem->virt_addr,ha,r->isz);
            rknn_run(r->ctx,NULL);
            float osc=qnt_scale(&r->oa[0]);
            int ozp=(r->oa[0].qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->oa[0].zp:0;
            signed char *op=(signed char*)r->omem[0]->virt_addr;
            float *fp=(float*)r->omem[0]->virt_addr;
            for(int v=0;v<VCHUNK;v++){
                float val=(r->oa[0].type==RKNN_TENSOR_INT8)?((float)(op[v]-ozp)*osc/alpha):(fp[v]/alpha);
                if(val>bv){bv=val;best=k*VCHUNK+v;}
            }
        }
    }
    if(out_tok)*out_tok=best;
    return best;
}

/* Release all 96 M=64 NPU contexts after prefill so Talker can load lazily. */
void e4b_release(void){
    if(!E10_ready)return;
    for(int i=0;i<NL;i++){
        RK *rks[4]={&E10L[i].qkv,&E10L[i].o,&E10L[i].mu,&E10L[i].md};
        for(int k=0;k<4;k++){
            RK *r=rks[k];
            if(r->imem) rknn_destroy_mem(r->ctx,r->imem);
            for(int j=0;j<8;j++) if(r->omem[j]) rknn_destroy_mem(r->ctx,r->omem[j]);
            if(r->ctx) rknn_destroy(r->ctx);
        }
    }
    E10_ready=0;
    printf("E10 PREFILL CONTEXTS RELEASED\n"); fflush(stdout);
}

int e4b_is_ready(void){return E10_ready;}

/* Save state in E7.1 format matching e5_load_state(). */
int e4b_save_state(const char *sd){
    char p[640],n[64];
    snprintf(p,sizeof(p),"%s/state_pos.bin",sd);
    FILE *fp=fopen(p,"wb"); if(!fp)return 1;
    int32_t v=E10_pos; fwrite(&v,sizeof(v),1,fp); fclose(fp);
    for(int i=0;i<NL;i++){
        snprintf(n,sizeof(n),"L%02d",i);
        if(E10L[i].full){
            char k[96],vv[96],l[96];
            snprintf(k,sizeof(k),"k_cache_%s",n);
            snprintf(vv,sizeof(vv),"v_cache_%s",n);
            snprintf(l,sizeof(l),"kv_len_%s",n);
            dump_f32(sd,k,E10S.k_cache[i],(size_t)E10S.kv_len[i]*HKV*HD);
            dump_f32(sd,vv,E10S.v_cache[i],(size_t)E10S.kv_len[i]*HKV*HD);
            snprintf(p,sizeof(p),"%s/%s.bin",sd,l);
            fp=fopen(p,"wb"); if(fp){fwrite(&E10S.kv_len[i],sizeof(int32_t),1,fp);fclose(fp);}
        }else{
            char g[96],c[96];
            snprintf(g,sizeof(g),"gdn_state_%s",n);
            snprintf(c,sizeof(c),"conv_hist_%s",n);
            dump_f32(sd,g,E10S.gdn_state[i],H*D*D);
            dump_f32(sd,c,E10S.conv_hist[i],3*QKV);
        }
    }
    return 0;
}

static int read_f32(const char *dir,const char *name,float *dst,size_t n){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f)return 1;
    size_t got=fread(dst,sizeof(float),n,f); fclose(f); return got!=n;
}
static int read_i32(const char *dir,const char *name,int *v){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f)return 1;
    int ok=(fread(v,sizeof(int),1,f)==1); fclose(f); return !ok;
}

int e4b_load_state(const char *sd){
    char p[640],n[64];
    int pos=0;
    if(read_i32(sd,"state_pos",&pos))return 1;
    session_reset(&E10S);
    E10_pos=pos;
    for(int i=0;i<NL;i++){
        snprintf(n,sizeof(n),"L%02d",i);
        if(E10L[i].full){
            char k[96],vv[96],l[96];
            snprintf(k,sizeof(k),"k_cache_%s",n);
            snprintf(vv,sizeof(vv),"v_cache_%s",n);
            snprintf(l,sizeof(l),"kv_len_%s",n);
            int kl=0; if(read_i32(sd,l,&kl))return 1;
            if(kl>MAXSEQ)return 1;
            E10S.kv_len[i]=kl;
            if(kl>0){
                if(read_f32(sd,k,E10S.k_cache[i],(size_t)kl*HKV*HD))return 1;
                if(read_f32(sd,vv,E10S.v_cache[i],(size_t)kl*HKV*HD))return 1;
            }
        }else{
            char g[96],c[96];
            snprintf(g,sizeof(g),"gdn_state_%s",n);
            snprintf(c,sizeof(c),"conv_hist_%s",n);
            if(read_f32(sd,g,E10S.gdn_state[i],(size_t)H*D*D))return 1;
            if(read_f32(sd,c,E10S.conv_hist[i],(size_t)3*QKV))return 1;
            E10S.has_state[i]=1;
        }
    }
    printf("E10 STATE LOADED pos=%d\n",pos); fflush(stdout);
    return 0;
}
#endif /* E10_LIB */
