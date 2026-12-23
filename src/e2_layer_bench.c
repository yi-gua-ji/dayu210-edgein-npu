// E2a: custom-runtime layer-0 GEMM subgraph bench (NPU GEMMs + CPU SiLU gate).
// Usage: e2_layer_bench <dir_with_rknn_and_npy>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "rknn_api.h"

#define M 64
#define HID 2048
#define FFN 6144

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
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

static float half2f(unsigned short h) {
    unsigned int s = (h & 0x8000u) << 16;
    unsigned int e = (h >> 10) & 0x1fu;
    unsigned int m = h & 0x3ffu;
    unsigned int f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3ffu;
            f = s | ((e + 127u - 15u) << 23) | (m << 13);
        }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 127u - 15u) << 23) | (m << 13);
    float out; memcpy(&out, &f, 4); return out;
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
    r->isz = in_elems * ((r->ia.type == RKNN_TENSOR_INT8 || r->ia.type == RKNN_TENSOR_FLOAT16) ? 2 : sizeof(float));
    r->imem = rknn_create_mem(r->ctx, r->isz);
    rknn_set_io_mem(r->ctx, r->imem, &r->ia);
    for (int i = 0; i < n_out; i++) {
        memset(&r->oa[i], 0, sizeof(r->oa[i])); r->oa[i].index = i;
        rknn_query(r->ctx, RKNN_QUERY_OUTPUT_ATTR, &r->oa[i], sizeof(r->oa[i]));
        int is16 = (r->oa[i].type == RKNN_TENSOR_INT8 || r->oa[i].type == RKNN_TENSOR_FLOAT16);
        r->omem[i] = rknn_create_mem(r->ctx, out_elems[i] * (is16 ? 2 : sizeof(float)));
        rknn_set_io_mem(r->ctx, r->omem[i], &r->oa[i]);
        r->out_n[i] = out_elems[i];
        r->out_f[i] = (float *)malloc(out_elems[i] * sizeof(float));
    }
    return 0;
}

static void decode_out(RK *r) {
    for (int i = 0, k = 0; k < 8 && r->out_f[i]; i++) {
        if (r->oa[i].type == RKNN_TENSOR_FLOAT16) {
            unsigned short *p = (unsigned short *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = half2f(p[j]);
        } else if (r->oa[i].type == RKNN_TENSOR_INT8) {
            signed char *p = (signed char *)r->omem[i]->virt_addr;
            for (size_t j = 0; j < r->out_n[i]; j++) r->out_f[i][j] = p[j] / 64.0f;
        } else {
            memcpy(r->out_f[i], r->omem[i]->virt_addr, r->out_n[i] * sizeof(float));
        }
    }
}

static double rk_run_bench(RK *r, const float *in, int iters) {
    if (r->ia.type == RKNN_TENSOR_FLOAT16) {
        // encode float -> half (simple truncate to half bits via float bit manipulation)
        unsigned short *p = (unsigned short *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz / 2; i++) p[i] = f2half(in[i]);
    } else if (r->ia.type == RKNN_TENSOR_INT8) {
        signed char *p = (signed char *)r->imem->virt_addr;
        for (size_t i = 0; i < r->isz; i++) p[i] = (signed char)(in[i] * 64.0f);
    } else {
        memcpy(r->imem->virt_addr, in, r->isz);
    }
    for (int i = 0; i < 2; i++) rknn_run(r->ctx, NULL);
    double t0 = now_ms();
    for (int i = 0; i < iters; i++) rknn_run(r->ctx, NULL);
    decode_out(r);
    return (now_ms() - t0) / iters;
}

static void stats(const char *tag, const float *p, size_t n) {
    double s = 0; for (size_t i = 0; i < n; i++) s += (double)p[i] * p[i];
    printf("  %-14s norm=%.4f  v0=%.5f v1=%.5f\n", tag, sqrt(s), p[0], p[1]);
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir>\n", argv[0]); return 1; }
    char p[512];
#define MK(f) (snprintf(p, sizeof(p), "%s/%s", argv[1], f), p)
    float *x = load_npy_f32(MK("e2_ref_x.npy"), M * HID);
    stats("X", x, M * HID);

    RK attn_in, attn_out, mlp_up, mlp_down;
    size_t ai_out[4] = {M * 16, M * 16, M * 6144, M * 2048};
    size_t mu_out[2] = {M * FFN, M * FFN};
    size_t md_out[1] = {M * HID};
    if (rk_load(&attn_in, MK("e2_attn_in.rknn"), M * HID, ai_out, 4)) return 1;
    if (rk_load(&mlp_up, MK("e2_mlp_up.rknn"), M * HID, mu_out, 2)) return 1;
    if (rk_load(&mlp_down, MK("e2_mlp_down.rknn"), M * FFN, md_out, 1)) return 1;
    if (rk_load(&attn_out, MK("e2_attn_out.rknn"), M * HID, md_out, 1)) return 1;
    printf("  types: ia=%d attn_in.oa=%d,%d,%d,%d mlp_up.oa=%d,%d mlp_down.oa=%d\n",
           attn_in.ia.type, attn_in.oa[0].type, attn_in.oa[1].type, attn_in.oa[2].type, attn_in.oa[3].type,
           mlp_up.oa[0].type, mlp_up.oa[1].type, mlp_down.oa[0].type);

    double t1 = rk_run_bench(&attn_in, x, 10);
    printf("  attn_in  : %.3f ms  a0=%.4f b0=%.4f qkv0=%.4f z0=%.4f\n", t1,
           attn_in.out_f[0][0], attn_in.out_f[1][0], attn_in.out_f[2][0], attn_in.out_f[3][0]);

    double t2 = rk_run_bench(&mlp_up, x, 10);
    float *gate = mlp_up.out_f[0], *uv = mlp_up.out_f[1];
    printf("  mlp_up   : %.3f ms  gate0=%.4f up0=%.4f\n", t2, gate[0], uv[0]);

    float *act = (float *)malloc(M * FFN * sizeof(float));
    double t3 = now_ms();
    for (size_t i = 0; i < M * FFN; i++) act[i] = (gate[i] / (1.0f + expf(-gate[i]))) * uv[i];
    double t_silu = now_ms() - t3;
    stats("SiLU*up", act, M * FFN);

    double t4 = rk_run_bench(&mlp_down, act, 10);
    stats("mlp_down", mlp_down.out_f[0], M * HID);
    double t5 = rk_run_bench(&attn_out, x, 10);
    stats("attn_out", attn_out.out_f[0], M * HID);

    printf("E2A RESULT: attn_in=%.3f ms mlp_up=%.3f ms silu=%.3f ms mlp_down=%.3f ms attn_out=%.3f ms TOTAL=%.3f ms\n",
           t1, t2, t_silu, t4, t5, t1 + t2 + t_silu + t4 + t5);
    fflush(stdout);
    return 0;
}
