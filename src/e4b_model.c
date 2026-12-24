// E4b: full 24-layer Thinker custom runtime forward (W8A8 NPU GEMM + CPU attention kernels).
// Verifies per-layer cosine against PyTorch float32 reference from e4b_calib.py.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <arm_neon.h>
#include "rknn_api.h"

#ifndef M
#define M 64
#endif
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
#define EPS 1e-6f

static int g_dbg = 0, g_cur_layer = 0, g_qnt_checked = 0;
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
    if (g_dbg && g_cur_layer == 0) {
        printf("  QNT %-22s in(t=%d q=%d fl=%d sc=%.6g zp=%d) out0(t=%d q=%d fl=%d sc=%.6g zp=%d)\n",
               strrchr(path,'/')+1, r->ia.type, r->ia.qnt_type, r->ia.fl, r->ia.scale, r->ia.zp,
               r->oa[0].type, r->oa[0].qnt_type, r->oa[0].fl, r->oa[0].scale, r->oa[0].zp);
    }
    return 0;
}
static void rk_run(RK *r, const float *in) {
    if (r->ia.type == RKNN_TENSOR_INT8) {
        float sc = qnt_scale(&r->ia);
        int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
        neon_quant8(in, (signed char *)r->imem->virt_addr, (int)r->isz, sc, zp);
        if (g_dbg && !g_qnt_checked) {
            g_qnt_checked = 1;
            float tv[64]; signed char qn[64], qs[64];
            for (int k = 0; k < 64; k++) tv[k] = in[k % (r->isz > 64 ? r->isz : 64)] * sc;
            neon_quant8(tv, qn, 64, sc, zp);
            for (int k = 0; k < 64; k++) {
                float v = tv[k] / sc + zp;
                qs[k] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)roundf(v));
            }
            int diff = 0; for (int k = 0; k < 64; k++) if (qn[k] != qs[k]) diff++;
            printf("QNT-SELFTEST diff=%d/64 sc=%.6g zp=%d first n=%d,%d,%d s=%d,%d,%d\n",
                   diff, sc, zp, qn[0], qn[1], qn[2], qs[0], qs[1], qs[2]);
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
            neon_dequant8((signed char *)r->omem[i]->virt_addr, r->out_f[i], (int)r->out_n[i], sc, zp);
        } else {
            memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
        }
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

// GatedDeltaNet kernel (E3/E3b), processes rows in CH=64 chunks.
// NOTE: each chunk starts from zero recurrent state (cross-chunk state propagation is E4b+).
static void gdn_kernel(const float *qkv, const float *z, const float *b, const float *a,
                       const float *wc, const float *Alog, const float *dtb, const float *nw,
                       float *core, int rows, float *state) {
    float *mqkv = (float *)malloc(CH * QKV * sizeof(float));
    // pre-transpose conv weights to NEON [c4*4 + tap] layout
    float32x4_t *W = (float32x4_t *)malloc((QKV / 4) * 4 * sizeof(float32x4_t));
    for (int c4 = 0; c4 < QKV / 4; c4++) {
        for (int k = 0; k < 4; k++) {
            float v[4] = {wc[(c4*4+0)*4+k], wc[(c4*4+1)*4+k],
                          wc[(c4*4+2)*4+k], wc[(c4*4+3)*4+k]};
            W[c4*4+k] = vld1q_f32(v);
        }
    }
    float *beta = (float *)malloc(CH * H * sizeof(float));
    float *gcum = (float *)malloc(CH * H * sizeof(float));
    float *decay = (float *)malloc(CH * CH * H * sizeof(float));
    float *qh = (float *)malloc(H * CH * D * sizeof(float));
    float *kh = (float *)malloc(H * CH * D * sizeof(float));
    float *vh = (float *)malloc(H * CH * D * sizeof(float));
    const float qscale = 1.0f / sqrtf((float)D);

    for (int cs = 0; cs < rows; cs += CH) {
        int cm = rows - cs < CH ? rows - cs : CH;
        const float *qkv_c = qkv + cs * QKV, *z_c = z + cs * HID;
        const float *b_c = b + cs * H, *a_c = a + cs * H;
        float *core_c = core + cs * HID;
        #pragma omp parallel for schedule(static)
        for (int t = 0; t < cm; t++) {
            float *out = mqkv + t * QKV;
            int gt = cs + t;
            const float *x0 = (gt >= 3) ? (qkv + (gt - 3) * QKV) : NULL;
            const float *x1 = (gt >= 2) ? (qkv + (gt - 2) * QKV) : NULL;
            const float *x2 = (gt >= 1) ? (qkv + (gt - 1) * QKV) : NULL;
            const float *x3 = qkv_c + t * QKV;
            for (int c4 = 0; c4 < QKV / 4; c4++) {
                int c = c4 * 4;
                float32x4_t s = vmulq_f32(W[c4*4+3], vld1q_f32(x3 + c));
                if (x2) s = vfmaq_f32(s, W[c4*4+2], vld1q_f32(x2 + c));
                if (x1) s = vfmaq_f32(s, W[c4*4+1], vld1q_f32(x1 + c));
                if (x0) s = vfmaq_f32(s, W[c4*4+0], vld1q_f32(x0 + c));
                vst1q_f32(out + c, vsilu_fast(s));
            }
        }
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < H; h++) {
            float gacc = 0;
            for (int t = 0; t < cm; t++) {
                beta[t * H + h] = sigmoid(b_c[t * H + h]);
                gacc += -expf(Alog[h]) * softplus(a_c[t * H + h] + dtb[h]);
                gcum[t * H + h] = gacc;
                for (int j = 0; j <= t; j++) decay[(h*CH+t)*CH+j] = fast_exp(gacc - gcum[j*H+h]);
                for (int j = t+1; j < cm; j++) decay[(h*CH+t)*CH+j] = 0;
            }
            for (int t = 0; t < cm; t++) {
                const float *src = mqkv + t * QKV;
                float *qp = qh + (h*CH+t)*D, *kp = kh + (h*CH+t)*D, *vp = vh + (h*CH+t)*D;
                float sq = 0, sk = 0;
                for (int d = 0; d < D; d++) {
                    qp[d] = src[h*D+d]; sq += qp[d]*qp[d];
                    kp[d] = src[D*H+h*D+d]; sk += kp[d]*kp[d];
                    vp[d] = src[2*D*H+h*D+d];
                }
                float rq = qscale / sqrtf(sq + EPS), rk = 1.0f / sqrtf(sk + EPS);
                for (int d = 0; d < D; d++) { qp[d] *= rq; kp[d] *= rk; }
            }
        }
        memset(core_c, 0, cm * HID * sizeof(float));
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < H; h++) {
            const float * __restrict__ qhh = qh + h*CH*D, *khh = kh + h*CH*D;
            float A[CH][CH]; for (int i=0;i<cm;i++) for(int j=0;j<cm;j++) A[i][j]=0;
            float kb[CH][D], vb[CH][D], vt[CH][D], QK[CH][CH];
            for (int i=0;i<cm;i++) {
                float bi = beta[i*H+h];
                for (int d=0;d<D;d++) { kb[i][d]=khh[i*D+d]*bi; vb[i][d]=vh[(h*CH+i)*D+d]*bi; }
            }
            for (int i=0;i<cm;i++) for(int j=0;j<=i;j++) {
                float s=0; const float *kj=khh+j*D;
                for(int d=0;d<D;d++) s+=kb[i][d]*kj[d];
                A[i][j]=(j<i)?(-s*decay[(h*CH+i)*CH+j]):0.0f;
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
            if (state) {
                // exact cross-chunk delta-rule recurrence (torch_chunk_gated_delta_rule)
                float *S = state + h * D * D;
                float kcd[CH][D], vnew[CH][D];
                for (int i=0;i<cm;i++) {
                    float32x4_t *kcdi=(float32x4_t *)kcd[i];
                    for (int d=0;d<D/4;d++) kcdi[d]=vdupq_n_f32(0.0f);
                    for (int j=0;j<=i;j++) {
                        float av=A[i][j]*expf(gcum[j*H+h]);
                        float32x4_t avv=vdupq_n_f32(av);
                        float32x4_t *kbj=(float32x4_t *)kb[j];
                        for (int d=0;d<D/4;d++) kcdi[d]=vfmaq_f32(kcdi[d],avv,kbj[d]);
                    }
                    float32x4_t *vpi=(float32x4_t *)vnew[i];
                    for (int d=0;d<D/4;d++) vpi[d]=vdupq_n_f32(0.0f);
                    for (int j=0;j<D;j++) {
                        float av=kcd[i][j]; float32x4_t avv=vdupq_n_f32(av);
                        const float32x4_t *Sj=(const float32x4_t *)(S+j*D);
                        for (int d=0;d<D/4;d++) vpi[d]=vfmaq_f32(vpi[d],avv,Sj[d]);
                    }
                    float32x4_t *vti=(float32x4_t *)vt[i];
                    for (int d=0;d<D/4;d++) vpi[d]=vsubq_f32(vti[d],vpi[d]);
                }
                for (int i=0;i<cm;i++) {
                    float *out = core_c + (i*H+h)*D;
                    float32x4_t *vout=(float32x4_t *)out;
                    float eg=expf(gcum[i*H+h]);
                    for (int d=0;d<D/4;d++) vout[d]=vdupq_n_f32(0.0f);
                    for (int j=0;j<D;j++) {
                        float av=qhh[i*D+j]*eg; float32x4_t avv=vdupq_n_f32(av);
                        const float32x4_t *Sj=(const float32x4_t *)(S+j*D);
                        for (int d=0;d<D/4;d++) vout[d]=vfmaq_f32(vout[d],avv,Sj[d]);
                    }
                    for (int j=0;j<=i;j++) {
                        float32x4_t av=vdupq_n_f32(QK[i][j]);
                        float32x4_t *vnj=(float32x4_t *)vnew[j];
                        for (int d=0;d<D/4;d++) vout[d]=vfmaq_f32(vout[d],av,vnj[d]);
                    }
                }
                float glast=gcum[(cm-1)*H+h], ed=expf(glast);
                float kd[CH];
                for (int i=0;i<cm;i++) kd[i]=expf(glast-gcum[i*H+h]);
                for (int a=0;a<D;a++) for (int d=0;d<D;d+=4) {
                    float32x4_t sv=vmulq_f32(vld1q_f32(S+a*D+d),vdupq_n_f32(ed));
                    for (int i=0;i<cm;i++) {
                        float kf=khh[i*D+a]*kd[i];
                        sv=vfmaq_f32(sv,vdupq_n_f32(kf),vld1q_f32(vnew[i]+d));
                    }
                    vst1q_f32(S+a*D+d,sv);
                }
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
            char fn[256]; snprintf(fn, sizeof(fn), "/data/local/tmp/rkllm-npu/e4b-m256/dbg_core_c%d.bin", cs / CH);
            FILE *df = fopen(fn, "wb"); if (df) { fwrite(core_c, sizeof(float), cm * HID, df); fclose(df); }
        }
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
    }
    free(mqkv); free(W); free(beta); free(gcum); free(decay); free(qh); free(kh); free(vh);
}

// full attention kernel: q_proj[rows,4096], k_proj[rows,512], v_proj[rows,512] -> ao[rows,2048]
static void full_attn_kernel(const float *qp, const float *kp, const float *vp,
                             const float *wq, const float *wk,
                             const float *cos_t, const float *sin_t, float *ao, int rows) {
    float *q = (float *)malloc(rows * HQ * HD * sizeof(float));
    float *k = (float *)malloc(rows * HKV * HD * sizeof(float));
    float *v = (float *)malloc(rows * HKV * HD * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < rows; t++) {
        const float *ct = cos_t + t * ROT, *st = sin_t + t * ROT;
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
        }
    }
    const float scale = 1.0f / sqrtf((float)HD);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < HQ; h++) {
        int kh = h / (HQ / HKV);
        float *scores = (float *)malloc(rows * sizeof(float));
        for (int i = 0; i < rows; i++) {
            const float *qi = q + (i * HQ + h) * HD;
            for (int j = 0; j <= i; j++) {
                const float *kj = k + (j * HKV + kh) * HD;
                float s = 0; for (int d = 0; d < HD; d++) s += qi[d] * kj[d];
                scores[j] = s * scale;
            }
            float mx = scores[0]; for (int j = 1; j <= i; j++) if (scores[j] > mx) mx = scores[j];
            for (int j = i + 1; j < ((i + 4) & ~3); j++) scores[j] = -1e30f;
            float sum = 0;
            for (int j = 0; j <= i; j += 4) {
                float32x4_t sc = vld1q_f32(scores + j);
                float32x4_t ex = vexp2_fast(vmulq_f32(vsubq_f32(sc, vdupq_n_f32(mx)), vdupq_n_f32(1.4426950408889634f)));
                vst1q_f32(scores + j, ex);
                sum += vaddvq_f32(ex);
            }
            float *out = ao + (i * HQ + h) * HD;
            memset(out, 0, HD * sizeof(float));
            for (int j = 0; j <= i; j++) {
                float p = scores[j] / sum;
                const float *vj = v + (j * HKV + kh) * HD;
                for (int d = 0; d < HD; d++) out[d] += p * vj[d];
            }
        }
        free(scores);
    }
    free(q); free(k); free(v);
}

typedef struct {
    RK qkv, o, mu, md;
    float *w_in, *w_post, *w_gdn_norm, *w_Alog, *w_dtb, *w_conv, *w_qnorm, *w_knorm;
    int full;
} Layer;

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [lazy]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    g_dbg = (getenv("E4B_DBG") != NULL);
    int lazy = (argc > 2 && strcmp(argv[2], "lazy") == 0);
    char p[640];
#define BIN(n) (snprintf(p,sizeof(p),"%s/%s.bin",dir,n),p)
#define RKNN(n) (snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n),p)

    float inv_freq[ROT / 2], cos_t[M * ROT], sin_t[M * ROT];
    for (int i = 0; i < ROT / 2; i++) inv_freq[i] = 1.0f / powf(1e7f, (float)(2 * i) / (float)ROT);
    for (int t = 0; t < M; t++) for (int i = 0; i < ROT; i++) {
        float f = (float)t * inv_freq[i % (ROT / 2)];
        cos_t[t * ROT + i] = cosf(f); sin_t[t * ROT + i] = sinf(f);
    }

    Layer L[NL]; memset(L, 0, sizeof(L));
    size_t lin_qkv[4] = {M*16, M*16, M*QKV, M*HID};
    size_t full_qkv[3] = {M*QDIM, M*KVDIM, M*KVDIM};
    size_t mu_out[2] = {M*FFN, M*FFN};
    size_t o_out[1] = {M*HID};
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
            printf("LOADED L%02d (%s)\n", i, L[i].full ? "full" : "linear"); fflush(stdout);
        }
    }

    float *x = load_f32(dir, "in_x", M*HID);
    float *w_final = load_f32(dir, "w_final_norm", HID);
    float *ref_final = load_f32(dir, "ref_final", M*HID);
    float *gdn_state = (float *)calloc(H * D * D, sizeof(float));
    float *h = (float *)malloc(M*HID*sizeof(float)), *x1 = (float *)malloc(M*HID*sizeof(float));
    float *h2 = (float *)malloc(M*HID*sizeof(float)), *act = (float *)malloc(M*FFN*sizeof(float));
    float *ao = (float *)malloc(M*HID*sizeof(float)), *ao_g = (float *)malloc(M*HID*sizeof(float));

    g_dbg = (getenv("E4B_DBG") != NULL);
    double t_all = now_ms();
    double sum_cos = 0;
    for (int i = 0; i < NL; i++) {
        g_cur_layer = i;
        char tag[32], n[64]; snprintf(tag, sizeof(tag), "L%02d_", i);
        if (lazy) {
            snprintf(n, sizeof(n), "%sqkv", tag);
            if (rk_load(&L[i].qkv, RKNN(n), M*HID, L[i].full ? full_qkv : lin_qkv, L[i].full ? 3 : 4)) return 1;
            snprintf(n, sizeof(n), "%so", tag);
            if (rk_load(&L[i].o, RKNN(n), M*HID, o_out, 1)) return 1;
            snprintf(n, sizeof(n), "%smlp_up", tag);
            if (rk_load(&L[i].mu, RKNN(n), M*HID, mu_out, 2)) return 1;
            snprintf(n, sizeof(n), "%smlp_down", tag);
            if (rk_load(&L[i].md, RKNN(n), M*FFN, o_out, 1)) return 1;
        }
        if (g_dbg && i == 0) { char fn[256]; snprintf(fn,sizeof(fn),"/data/local/tmp/rkllm-npu/e4b-m256/dbg_L00_qkv.bin"); FILE *f=fopen(fn,"wb"); fwrite(L[0].qkv.out_f[2],sizeof(float),M*QKV,f); fclose(f); }
        double t0 = now_ms(), t_a, t_b, t_c, t_d, t_e, t_f, t_g;
        rmsnorm(x, L[i].w_in, h, M, HID); t_a = now_ms();
        rk_run(&L[i].qkv, h); t_b = now_ms();
        if (L[i].full) {
            full_attn_kernel(L[i].qkv.out_f[0], L[i].qkv.out_f[1], L[i].qkv.out_f[2],
                             L[i].w_qnorm, L[i].w_knorm, cos_t, sin_t, ao, M);
            #pragma omp parallel for schedule(static)
            for (int t = 0; t < M; t++) {
                for (int hh = 0; hh < HQ; hh++) {
                    const float *g = L[i].qkv.out_f[0] + t * QDIM + hh * (HD * 2) + HD;
                    float *dst = ao_g + t * HID + hh * HD;
                    const float *src = ao + t * HID + hh * HD;
                    for (int d = 0; d < HD; d += 4)
                        vst1q_f32(dst + d, vmulq_f32(vld1q_f32(src + d), vsigmoid_fast(vld1q_f32(g + d))));
                }
            }
            t_c = now_ms();
            rk_run(&L[i].o, ao_g);
        } else {
            memset(gdn_state, 0, H * D * D * sizeof(float));
            gdn_kernel(L[i].qkv.out_f[2], L[i].qkv.out_f[3], L[i].qkv.out_f[1], L[i].qkv.out_f[0],
                       L[i].w_conv, L[i].w_Alog, L[i].w_dtb, L[i].w_gdn_norm, ao, M,
                       (M > CH && !getenv("E4B_NOSTATE")) ? gdn_state : NULL);
            t_c = now_ms();
            rk_run(&L[i].o, ao);
        }
        t_d = now_ms();
        if (g_dbg && i == 0) { char fn[256];
            snprintf(fn,sizeof(fn),"/data/local/tmp/rkllm-npu/e4b-m256/dbg_L00_normed.bin"); FILE *f=fopen(fn,"wb"); fwrite(ao,sizeof(float),M*HID,f); fclose(f);
            snprintf(fn,sizeof(fn),"/data/local/tmp/rkllm-npu/e4b-m256/dbg_L00_ao.bin"); f=fopen(fn,"wb"); fwrite(L[0].o.out_f[0],sizeof(float),M*HID,f); fclose(f); }
        for (int j = 0; j < M*HID; j++) x1[j] = x[j] + L[i].o.out_f[0][j];
        rmsnorm(x1, L[i].w_post, h2, M, HID); t_e = now_ms();
        rk_run(&L[i].mu, h2); t_f = now_ms();
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < M*FFN; j += 4)
            vst1q_f32(act + j, vmulq_f32(vsilu_fast(vld1q_f32(L[i].mu.out_f[0] + j)),
                                         vld1q_f32(L[i].mu.out_f[1] + j)));
        t_g = now_ms();
        if (g_dbg && i == 0) { char fn[256];
            snprintf(fn,sizeof(fn),"/data/local/tmp/rkllm-npu/e4b-m256/dbg_L00_act.bin"); FILE *f=fopen(fn,"wb"); fwrite(act,sizeof(float),M*FFN,f); fclose(f); }
        rk_run(&L[i].md, act);
        if (g_dbg && i == 0) { char fn[256];
            snprintf(fn,sizeof(fn),"/data/local/tmp/rkllm-npu/e4b-m256/dbg_L00_down.bin"); FILE *f=fopen(fn,"wb"); fwrite(L[0].md.out_f[0],sizeof(float),M*HID,f); fclose(f); }
        for (int j = 0; j < M*HID; j++) x[j] = x1[j] + L[i].md.out_f[0][j];
        double dt = now_ms() - t0;
        snprintf(n, sizeof(n), "L%02d_ref_out", i);
        float *ref = load_f32(dir, n, M*HID);
        double cs = cosine(x, ref, M*HID);
        sum_cos += cs;
        printf("L%02d %-6s cos=%.6f  %.1f ms  [ln1=%.2f qkv=%.2f kern=%.2f o=%.2f ln2=%.2f up=%.2f silu=%.2f down=%.2f]\n",
               i, L[i].full ? "full" : "linear", cs, dt,
               t_a - t0, t_b - t_a, t_c - t_b, t_d - t_c, t_e - t_d, t_f - t_e, t_g - t_f, now_ms() - t_g);
        fflush(stdout);
        free(ref);
        if (lazy) {
            rknn_destroy(L[i].qkv.ctx); rknn_destroy(L[i].o.ctx);
            rknn_destroy(L[i].mu.ctx); rknn_destroy(L[i].md.ctx);
        }
    }
    rmsnorm(x, w_final, h, M, HID);
    double cos_final = cosine(h, ref_final, M*HID);
    dump_f32(dir, "out_final", h, M*HID);
    printf("E4B FULL MODEL RESULT: avg_cos=%.6f cos_final=%.6f  total=%.1f ms\n",
           sum_cos / NL, cos_final, now_ms() - t_all);
    fflush(stdout);
    return 0;
}
