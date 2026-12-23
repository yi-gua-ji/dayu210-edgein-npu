// E2b: custom-runtime layer-0 GEMM subgraphs, supports FP16 and W8A8.
// Uses RKNN queried scales for INT8 encode/decode, multi-threaded SiLU,
// and writes output vectors to .bin for host-side cosine validation.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include "rknn_api.h"

#define M 64
#define HID 2048
#define FFN 6144

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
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

static float *load_npy_f32(const char *path, size_t expect) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("open fail %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char pre[10]; fread(pre, 1, 10, f);
    int hlen = pre[8] | (pre[9] << 8);
    long data_off = ((10 + hlen + 63) / 64) * 64;
    fseek(f, data_off, SEEK_SET);
    size_t n = (sz - ftell(f)) / sizeof(float);
    if (n != expect) { printf("npy %s count=%zu expect=%zu\n", path, n, expect); exit(1); }
    float *p = (float *)malloc(n * sizeof(float));
    fread(p, sizeof(float), n, f);
    fclose(f);
    return p;
}

typedef struct {
    rknn_context ctx;
    rknn_tensor_mem *imem, *omem[8];
    rknn_tensor_attr ia, oa[8];
    float *out_f[8];
    size_t out_n[8];
    size_t isz;
} RK;

static int rk_load(RK *r, const char *path, size_t in_elems,
                   const size_t *out_elems, int n_out) {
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
    printf("  LOAD %-24s in(t=%d q=%d fl=%d zp=%d sc=%.6g) out(t=%d q=%d fl=%d zp=%d sc=%.6g)\n",
           strrchr(path, '/') + 1, r->ia.type, r->ia.qnt_type, r->ia.fl, r->ia.zp, r->ia.scale,
           r->oa[0].type, r->oa[0].qnt_type, r->oa[0].fl, r->oa[0].zp, r->oa[0].scale);
    return 0;
}

static float qnt_scale(const rknn_tensor_attr *a) {
    if (a->qnt_type == RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f, -a->fl);
    if (a->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale > 0) return a->scale;
    return 1.0f / 64.0f;
}

static void decode_out(RK *r) {
    for (int i = 0; r->out_f[i]; i++) {
        float sc = qnt_scale(&r->oa[i]);
        int zp = (r->oa[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->oa[i].zp : 0;
        if (r->oa[i].type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = half2f(p[j]);
        } else if (r->oa[i].type == RKNN_TENSOR_INT8) {
            signed char *p = (signed char *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = (float)(p[j] - zp) * sc;
        } else {
            memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
        }
    }
}

static void encode_in(RK *r, const float *in) {
    if (r->ia.type == RKNN_TENSOR_FLOAT16) {
        unsigned short *p = (unsigned short *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz / 2; i++) p[i] = f2half(in[i]);
    } else if (r->ia.type == RKNN_TENSOR_INT8) {
        float sc = qnt_scale(&r->ia);
        int zp = (r->ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? r->ia.zp : 0;
        signed char *p = (signed char *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz; i++) {
            float v = in[i] / sc + zp;
            p[i] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)roundf(v));
        }
    } else {
        memcpy(r->imem->virt_addr, in, r->isz);
    }
}

static double rk_run_bench(RK *r, const float *in, int iters) {
    encode_in(r, in);
    for (int i = 0; i < 2; i++) rknn_run(r->ctx, NULL);
    double t0 = now_ms();
    for (int i = 0; i < iters; i++) rknn_run(r->ctx, NULL);
    decode_out(r);
    return (now_ms() - t0) / iters;
}

static void save_vec(const char *dir, const char *tag, const float *p, size_t n) {
    char path[512]; snprintf(path, sizeof(path), "%s/out_%s.bin", dir, tag);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(p, sizeof(float), n, f); fclose(f); }
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [w8a8]\n", argv[0]); return 1; }
    int w8 = (argc > 2 && strcmp(argv[2], "w8a8") == 0);
    char p[512];
#define MK(f) (snprintf(p, sizeof(p), "%s/%s", argv[1], f), p)
    float *x = load_npy_f32(MK("e2_ref_x.npy"), M * HID);

    RK attn_in, attn_out, mlp_up, mlp_down;
    size_t ai_out[4] = {M * 16, M * 16, M * 6144, M * 2048};
    size_t mu_out[2] = {M * FFN, M * FFN};
    size_t md_out[1] = {M * HID};
    const char *suf = w8 ? "_w8a8.rknn" : ".rknn";
#define MK_RK(f) (snprintf(p, sizeof(p), "%s/%s%s", argv[1], f, suf), p)
    if (rk_load(&attn_in, MK_RK("e2_attn_in"), M * HID, ai_out, 4)) return 1;
    if (rk_load(&mlp_up, MK_RK("e2_mlp_up"), M * HID, mu_out, 2)) return 1;
    if (rk_load(&mlp_down, MK_RK("e2_mlp_down"), M * FFN, md_out, 1)) return 1;
    if (rk_load(&attn_out, MK_RK("e2_attn_out"), M * HID, md_out, 1)) return 1;

    double t1 = rk_run_bench(&attn_in, x, 10);
    double t2 = rk_run_bench(&mlp_up, x, 10);
    float *gate = mlp_up.out_f[0], *uv = mlp_up.out_f[1];
    float *act = (float *)malloc(M * FFN * sizeof(float));
    double t3 = now_ms();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M * FFN; i++) {
        float g = gate[i];
        act[i] = (g / (1.0f + expf(-g))) * uv[i];
    }
    double t_silu = now_ms() - t3;

    double t4 = rk_run_bench(&mlp_down, act, 10);
    double t5 = rk_run_bench(&attn_out, x, 10);
    const char *pre = w8 ? "w8_" : "fp_";
    char tag[64];
    snprintf(tag, sizeof(tag), "%sattn_in_a", pre); save_vec(argv[1], tag, attn_in.out_f[0], ai_out[0]);
    snprintf(tag, sizeof(tag), "%sattn_in_b", pre); save_vec(argv[1], tag, attn_in.out_f[1], ai_out[1]);
    snprintf(tag, sizeof(tag), "%sattn_in_qkv", pre); save_vec(argv[1], tag, attn_in.out_f[2], ai_out[2]);
    snprintf(tag, sizeof(tag), "%sattn_in_z", pre); save_vec(argv[1], tag, attn_in.out_f[3], ai_out[3]);
    snprintf(tag, sizeof(tag), "%smlp_up_gate", pre); save_vec(argv[1], tag, gate, M * FFN);
    snprintf(tag, sizeof(tag), "%smlp_up_up", pre); save_vec(argv[1], tag, uv, M * FFN);
    snprintf(tag, sizeof(tag), "%smlp_down", pre); save_vec(argv[1], tag, mlp_down.out_f[0], M * HID);
    snprintf(tag, sizeof(tag), "%sattn_out", pre); save_vec(argv[1], tag, attn_out.out_f[0], M * HID);

    printf("E2B RESULT(%s): attn_in=%.3f ms mlp_up=%.3f ms silu_mt=%.3f ms mlp_down=%.3f ms attn_out=%.3f ms TOTAL=%.3f ms\n",
           w8 ? "W8A8" : "FP16", t1, t2, t_silu, t4, t5, t1 + t2 + t_silu + t4 + t5);
    fflush(stdout);
    return 0;
}
