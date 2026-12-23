// E4: complete single-layer (linear_attention) custom runtime loop.
// Flow: RMSNorm -> NPU e2_attn_in(W8A8) -> CPU GatedDeltaNet -> NPU e2_attn_out(W8A8)
//       -> residual -> RMSNorm -> NPU e2_mlp_up(W8A8) -> CPU SiLU -> NPU e2_mlp_down(W8A8) -> residual
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "rknn_api.h"

#define M 64
#define H 16
#define D 128
#define QKV 6144
#define HID 2048
#define FFN 6144
#define EPS 1e-6f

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
static inline float softplus(float x) { return x > 20 ? x : log1pf(fast_exp(x)); }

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

// GatedDeltaNet kernel (E3), inputs a,b,qkv,z from NPU attn_in, output normed [M,HID]
static void gdn_kernel(const float *qkv, const float *z, const float *b, const float *a,
                       const float *wc, const float *Alog, const float *dtb, const float *nw,
                       float *core) {
    float *mqkv = (float *)malloc(M * QKV * sizeof(float));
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
    float *beta = (float *)malloc(M * H * sizeof(float));
    float *gcum = (float *)malloc(M * H * sizeof(float));
    float *decay = (float *)malloc(M * M * H * sizeof(float));
    float *q = (float *)malloc(M * H * D * sizeof(float));
    float *k = (float *)malloc(M * H * D * sizeof(float));
    float *v = (float *)malloc(M * H * D * sizeof(float));
    float *qh = (float *)malloc(H * M * D * sizeof(float));
    float *kh = (float *)malloc(H * M * D * sizeof(float));
    float *vh = (float *)malloc(H * M * D * sizeof(float));
    const float qscale = 1.0f / sqrtf((float)D);
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        float gacc = 0;
        for (int t = 0; t < M; t++) {
            beta[t * H + h] = sigmoid(b[t * H + h]);
            gacc += -expf(Alog[h]) * softplus(a[t * H + h] + dtb[h]);
            gcum[t * H + h] = gacc;
            for (int j = 0; j <= t; j++) decay[(h*M+t)*M+j] = expf(gacc - gcum[j*H+h]);
            for (int j = t+1; j < M; j++) decay[(h*M+t)*M+j] = 0;
        }
        for (int t = 0; t < M; t++) {
            float *qp = q + (t*H+h)*D, *kp = k + (t*H+h)*D, *vp = v + (t*H+h)*D;
            const float *src = mqkv + t * QKV;
            float sq = 0, sk = 0;
            for (int d = 0; d < D; d++) {
                qp[d] = src[h*D+d]; sq += qp[d]*qp[d];
                kp[d] = src[D*H+h*D+d]; sk += kp[d]*kp[d];
                vp[d] = src[2*D*H+h*D+d];
            }
            float rq = qscale / sqrtf(sq + EPS), rk = 1.0f / sqrtf(sk + EPS);
            for (int d = 0; d < D; d++) {
                qp[d] *= rq; kp[d] *= rk;
                qh[(h*M+t)*D+d] = qp[d]; kh[(h*M+t)*D+d] = kp[d]; vh[(h*M+t)*D+d] = vp[d];
            }
        }
    }
    memset(core, 0, M * HID * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        const float * __restrict__ qhh = qh + h*M*D, *khh = kh + h*M*D, *vhh = vh + h*M*D;
        float A[64][64]; for (int i=0;i<M;i++) for(int j=0;j<M;j++) A[i][j]=0;
        float kb[64][D], vb[64][D], vt[64][D], QK[64][64];
        for (int i=0;i<M;i++) {
            float bi = beta[i*H+h];
            for (int d=0;d<D;d++) { kb[i][d]=khh[i*D+d]*bi; vb[i][d]=vhh[i*D+d]*bi; }
        }
        for (int i=0;i<M;i++) for(int j=0;j<=i;j++) {
            float s=0; const float *kj=khh+j*D;
            for(int d=0;d<D;d++) s+=kb[i][d]*kj[d];
            A[i][j]=(j<i)?(-s*decay[(h*M+i)*M+j]):0.0f;
        }
        for (int i=1;i<M;i++) for(int j=0;j<i;j++) {
            float s=0; for(int m=j;m<i;m++) s+=A[i][m]*A[m][j]; A[i][j]+=s;
        }
        for (int i=0;i<M;i++) A[i][i]+=1.0f;
        for (int i=0;i<M;i++) for(int d=0;d<D;d++) {
            float s=0; for(int j=0;j<=i;j++) s+=A[i][j]*vb[j][d]; vt[i][d]=s;
        }
        for (int i=0;i<M;i++) {
            const float *qp=qhh+i*D;
            for(int j=0;j<=i;j++) {
                const float *kj=khh+j*D; float s=0;
                for(int e=0;e<D;e++) s+=qp[e]*kj[e];
                QK[i][j]=s*decay[(h*M+i)*M+j];
            }
            for(int j=i+1;j<M;j++) QK[i][j]=0;
        }
        for (int i=0;i<M;i++) {
            float *out = core + (i*H+h)*D;
            for(int d=0;d<D;d++) { float s=0; for(int j=0;j<=i;j++) s+=QK[i][j]*vt[j][d]; out[d]=s; }
        }
    }
    #pragma omp parallel for schedule(static)
    for (int t=0;t<M;t++) for (int h=0;h<H;h++) {
        float *cp = core+(t*H+h)*D; const float *zp = z+(t*H+h)*D;
        float var=0; for(int d=0;d<D;d++) var+=cp[d]*cp[d];
        float r=1.0f/sqrtf(var/D+EPS);
        for(int d=0;d<D;d++) cp[d]=nw[d]*(cp[d]*r)*silu(zp[d]);
    }
    free(mqkv); free(beta); free(gcum); free(decay); free(q); free(k); free(v); free(qh); free(kh); free(vh);
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [fp16]\n", argv[0]); return 1; }
    g_fp16 = (argc > 2 && strcmp(argv[2], "fp16") == 0);
    const char *dir = argv[1];
    char p[512];
#define BIN(n) (snprintf(p,sizeof(p),"%s/%s.bin",dir,n),p)
#define RKNN(n) (snprintf(p,sizeof(p),"%s/%s%s.rknn",dir,n,g_fp16?"":"_w8a8"),p)
    float *x = load_f32(dir, "in_x", M*HID);
    float *w_in_ln = load_f32(dir, "w_in_ln", HID);
    float *w_post_ln = load_f32(dir, "w_post_ln", HID);
    float *ref_x1 = load_f32(dir, "ref_x1", M*HID);
    float *ref_out = load_f32(dir, "ref_layer_out", M*HID);
    float *ref_h = load_f32(dir, "ref_h", M*HID);
    float *ref_h2 = load_f32(dir, "ref_h2", M*HID);
    float *wc = load_f32(dir, "w_conv", QKV*4);
    float *Alog = load_f32(dir, "w_A_log", H);
    float *dtb = load_f32(dir, "w_dt_bias", H);
    float *nw = load_f32(dir, "w_norm", D);

    RK r_ai, r_ao, r_mu, r_md;
    size_t ai_out[4] = {M*16, M*16, M*QKV, M*HID};
    size_t mu_out[2] = {M*FFN, M*FFN};
    size_t md_out[1] = {M*HID};
    if (rk_load(&r_ai, RKNN("e2_attn_in"), M*HID, ai_out, 4)) return 1;
    if (rk_load(&r_ao, RKNN("e2_attn_out"), M*HID, md_out, 1)) return 1;
    if (rk_load(&r_mu, RKNN("e2_mlp_up"), M*HID, mu_out, 2)) return 1;
    if (rk_load(&r_md, RKNN("e2_mlp_down"), M*FFN, md_out, 1)) return 1;

    double t0 = now_ms();
    float *h = (float *)malloc(M*HID*sizeof(float)), *x1 = (float *)malloc(M*HID*sizeof(float));
    float *h2 = (float *)malloc(M*HID*sizeof(float)), *act = (float *)malloc(M*FFN*sizeof(float));
    float *out = (float *)malloc(M*HID*sizeof(float));

    double s = now_ms();
    rmsnorm(x, w_in_ln, h, M, HID);
    double t_ln1 = now_ms() - s;
    printf("  cos_h(ln1)=%.6f\n", cosine(h, ref_h, M*HID));
    printf("  x0=%.5f x1=%.5f w0=%.5f w1=%.5f h0=%.5f h1=%.5f refh0=%.5f refh1=%.5f\n",
           x[0], x[1], w_in_ln[0], w_in_ln[1], h[0], h[1], ref_h[0], ref_h[1]);
    s = now_ms(); rk_run(&r_ai, h);
    double t_ai = now_ms() - s;
    printf("  cos_ai a=%.6f b=%.6f qkv=%.6f z=%.6f\n",
           cosine(r_ai.out_f[0], load_f32(dir,"ref_a",M*16), M*16),
           cosine(r_ai.out_f[1], load_f32(dir,"ref_b",M*16), M*16),
           cosine(r_ai.out_f[2], load_f32(dir,"ref_qkv",M*QKV), M*QKV),
           cosine(r_ai.out_f[3], load_f32(dir,"ref_z",M*HID), M*HID));
    {
        float *ra = load_f32(dir,"ref_a",M*16), *rq = load_f32(dir,"ref_qkv",M*QKV), *rz = load_f32(dir,"ref_z",M*HID);
        double x=0,y=0,z=0; for(int i=0;i<M*16;i++){x+=(double)r_ai.out_f[0][i]*r_ai.out_f[0][i]; y+=(double)ra[i]*ra[i];}
        for(int i=0;i<M*QKV;i++) z+=(double)r_ai.out_f[2][i]*r_ai.out_f[2][i];
        double u=0,v=0; for(int i=0;i<M*HID;i++){u+=(double)r_ai.out_f[3][i]*r_ai.out_f[3][i]; v+=(double)rz[i]*rz[i];}
        printf("  norms a=%.5f(ref %.5f) qkv=%.5f(ref %.5f) z=%.5f(ref %.5f)\n",
               sqrt(x),sqrt(y),sqrt(z),sqrt(0.0+0),sqrt(u),sqrt(v));
        free(ra); free(rq); free(rz);
    }
    s = now_ms(); gdn_kernel(r_ai.out_f[2], r_ai.out_f[3], r_ai.out_f[1], r_ai.out_f[0], wc, Alog, dtb, nw, h2);
    double t_gdn = now_ms() - s;
    printf("  cos_gdn(normed)=%.6f\n", cosine(h2, load_f32(dir,"ref_normed",M*HID), M*HID));
    s = now_ms(); rk_run(&r_ao, h2);
    double t_ao = now_ms() - s;
    for (int i=0;i<M*HID;i++) x1[i] = x[i] + r_ao.out_f[0][i];
    double cos_x1 = cosine(x1, ref_x1, M*HID);
    printf("  cos_x1=%.6f\n", cos_x1);

    s = now_ms(); rmsnorm(x1, w_post_ln, h, M, HID);
    double t_ln2 = now_ms() - s;
    printf("  cos_h2(ln2)=%.6f\n", cosine(h, ref_h2, M*HID));
    s = now_ms(); rk_run(&r_mu, h);
    double t_mu = now_ms() - s;
    s = now_ms();
    #pragma omp parallel for schedule(static)
    for (int i=0;i<M*FFN;i++) act[i] = silu(r_mu.out_f[0][i]) * r_mu.out_f[1][i];
    double t_silu = now_ms() - s;
    s = now_ms(); rk_run(&r_md, act);
    double t_md = now_ms() - s;
    for (int i=0;i<M*HID;i++) out[i] = x1[i] + r_md.out_f[0][i];
    double cos_out = cosine(out, ref_out, M*HID);
    double t_total = now_ms() - t0;

    printf("E4 LAYER RESULT: cos_x1=%.6f cos_out=%.6f\n", cos_x1, cos_out);
    double na=0, nb=0; for(int i=0;i<M*HID;i++){na+=(double)out[i]*out[i]; nb+=(double)ref_out[i]*ref_out[i];}
    printf("  out_norm=%.5f ref_norm=%.5f\n", sqrt(na), sqrt(nb));
    printf("  ln1=%.3f attn_in=%.3f gdn=%.3f attn_out=%.3f ln2=%.3f mlp_up=%.3f silu=%.3f mlp_down=%.3f TOTAL=%.3f ms\n",
           t_ln1, t_ai, t_gdn, t_ao, t_ln2, t_mu, t_silu, t_md, t_total);
    fflush(stdout);
    return 0;
}
