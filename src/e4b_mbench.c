// E4b-M: W8A8 RKNN subgraph throughput vs token batch M (64/128/256).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "rknn_api.h"

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
static float qnt_scale(const rknn_tensor_attr *a) {
    if (a->qnt_type == RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f, -a->fl);
    if (a->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale > 0) return a->scale;
    return 1.0f / 64.0f;
}
typedef struct {
    rknn_context ctx; rknn_tensor_mem *imem, *omem[8];
    rknn_tensor_attr ia, oa[8]; size_t out_n[8], isz;
} RK;
static int rk_load(RK *r, const char *path, size_t in_elems, const size_t *out_elems, int n_out) {
    memset(r, 0, sizeof(*r));
    if (rknn_init(&r->ctx, (void *)path, 0, 0, NULL) < 0) { printf("init fail %s\n", path); return 1; }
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
    } else memcpy(r->imem->virt_addr, in, r->isz);
    rknn_run(r->ctx, NULL);
}
static double bench(RK *r, const float *in, int n) {
    for (int k = 0; k < 2; k++) rk_run(r, in);
    double t0 = now_ms();
    for (int k = 0; k < n; k++) rk_run(r, in);
    return (now_ms() - t0) / n;
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: %s <dir> <M> [linear|full]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    int M = atoi(argv[2]);
    int full = (argc > 3 && strcmp(argv[3], "full") == 0);
    char p[640];
    float *x = (float *)malloc(M * 2048 * sizeof(float));
    float *act = (float *)malloc(M * 6144 * sizeof(float));
    unsigned int seed = 12345;
    for (int i = 0; i < M * 2048; i++) { seed = seed * 1664525u + 1013904223u; x[i] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.4f; }
    for (int i = 0; i < M * 6144; i++) { seed = seed * 1664525u + 1013904223u; act[i] = ((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.4f; }

    size_t lin_qkv[4] = {(size_t)M*16, (size_t)M*16, (size_t)M*6144, (size_t)M*2048};
    size_t full_qkv[3] = {(size_t)M*4096, (size_t)M*512, (size_t)M*512};
    size_t mu[2] = {(size_t)M*6144, (size_t)M*6144};
    size_t one[1] = {(size_t)M*2048};
    RK r_qkv, r_o, r_mu, r_md;
    int nq = full ? 3 : 4;
    snprintf(p, sizeof(p), "%s/qkv_w8a8.rknn", dir);
    if (rk_load(&r_qkv, p, M*2048, full ? full_qkv : lin_qkv, nq)) return 1;
    snprintf(p, sizeof(p), "%s/o_w8a8.rknn", dir);
    if (rk_load(&r_o, p, M*2048, one, 1)) return 1;
    snprintf(p, sizeof(p), "%s/mlp_up_w8a8.rknn", dir);
    if (rk_load(&r_mu, p, M*2048, mu, 2)) return 1;
    snprintf(p, sizeof(p), "%s/mlp_down_w8a8.rknn", dir);
    if (rk_load(&r_md, p, M*6144, one, 1)) return 1;

    double t1 = bench(&r_qkv, x, 6);
    double t2 = bench(&r_o, x, 6);
    double t3 = bench(&r_mu, x, 6);
    double t4 = bench(&r_md, act, 6);
    double tot = t1 + t2 + t3 + t4;
    printf("MBENCH %-5s M=%3d  qkv=%.2f  o=%.2f  up=%.2f  down=%.2f  TOTAL=%.2f ms  %.1f tok/s\n",
           full ? "full" : "linear", M, t1, t2, t3, t4, tot, M / (tot / 1000.0));
    fflush(stdout);
    return 0;
}
