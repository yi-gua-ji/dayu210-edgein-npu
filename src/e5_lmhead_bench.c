// E5.1: standalone LM Head W8A8 accuracy + latency probe on DAYU210
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "rknn_api.h"

#define M 64
#define HID 2048
#define VOCAB 248320
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec/1e6; }
static float qnt_scale(const rknn_tensor_attr *a) {
    if (a->qnt_type == RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f, -a->fl);
    if (a->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale > 0) return a->scale;
    return 1.0f / 64.0f;
}
static int cmp_double(const void *a, const void *b) { double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [core0:0|1]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    int core0 = (argc > 2) ? atoi(argv[2]) : 1;
    char p[512];
    snprintf(p, sizeof(p), "%s/lm_head_w8a8.rknn", dir);

    rknn_context ctx = 0;
    if (rknn_init(&ctx, p, 0, 0, NULL) < 0) { printf("rknn_init FAIL\n"); return 1; }
    rknn_set_core_mask(ctx, core0 ? RKNN_NPU_CORE_0 : RKNN_NPU_CORE_0_1_2);
    rknn_tensor_attr ia, oa;
    memset(&ia, 0, sizeof(ia)); ia.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    memset(&oa, 0, sizeof(oa)); oa.index = 0;
    rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa));
    printf("LMHEAD in(t=%d q=%d fl=%d sc=%.6g zp=%d) out(t=%d q=%d fl=%d sc=%.6g zp=%d) core0=%d\n",
           ia.type, ia.qnt_type, ia.fl, ia.scale, ia.zp,
           oa.type, oa.qnt_type, oa.fl, oa.scale, oa.zp, core0); fflush(stdout);

    rknn_tensor_mem *imem = rknn_create_mem(ctx, M * HID);
    rknn_set_io_mem(ctx, imem, &ia);
    size_t out_bytes = M * VOCAB * (oa.type == RKNN_TENSOR_INT8 ? 1 : 4);
    rknn_tensor_mem *omem = rknn_create_mem(ctx, out_bytes);
    rknn_set_io_mem(ctx, omem, &oa);

    float *in_f = (float *)malloc(M * HID * sizeof(float));
    float *logits = (float *)malloc(M * VOCAB * sizeof(float));
    float *ref = (float *)malloc(M * VOCAB * sizeof(float));
    int32_t *ref_top1 = (int32_t *)malloc(M * sizeof(int32_t));
    snprintf(p, sizeof(p), "%s/ref_final.bin", dir);
    FILE *f = fopen(p, "rb"); if (!f) { printf("missing ref_final\n"); return 1; }
    fread(in_f, sizeof(float), M * HID, f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_logits.bin", dir);
    f = fopen(p, "rb"); if (!f) { printf("missing ref_logits\n"); return 1; }
    fread(ref, sizeof(float), M * VOCAB, f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_top1.bin", dir);
    f = fopen(p, "rb"); if (!f) { printf("missing ref_top1\n"); return 1; }
    fread(ref_top1, sizeof(int32_t), M, f); fclose(f);

    // quantize input (DFP or affine)
    float isc = qnt_scale(&ia);
    int izp = (ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? ia.zp : 0;
    signed char *ip = (signed char *)imem->virt_addr;
    for (size_t i = 0; i < M * HID; i++) {
        float v = in_f[i] / isc + izp;
        ip[i] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)(v >= 0 ? v + 0.5f : v - 0.5f));
    }

    double times[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        int ret = rknn_run(ctx, NULL);
        if (ret != 0) { printf("rknn_run FAIL %d\n", ret); return 2; }
        times[r] = now_ms() - t0;
    }
    qsort(times, 5, sizeof(double), cmp_double);
    printf("LATENCY median=%.2f ms  min=%.2f max=%.2f\n", times[2], times[0], times[4]);

    float osc = qnt_scale(&oa);
    int ozp = (oa.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? oa.zp : 0;
    signed char *op = (signed char *)omem->virt_addr;
    double dot = 0, na = 0, nb = 0;
    int hit = 0;
    for (int t = 0; t < M; t++) {
        int best = 0; float bv = -1e30f;
        for (int v = 0; v < VOCAB; v++) {
            float val = (oa.type == RKNN_TENSOR_INT8) ? (float)(op[t*VOCAB+v] - ozp) * osc
                      : ((float *)omem->virt_addr)[t*VOCAB+v];
            logits[t*VOCAB+v] = val;
            if (val > bv) { bv = val; best = v; }
            float rf = ref[t*VOCAB+v];
            dot += (double)val * rf; na += (double)val * val; nb += (double)rf * rf;
        }
        if (best == ref_top1[t]) hit++;
    }
    printf("LMHEAD RESULT: logits_cos=%.6f  norm=%.4f ref=%.4f  top1=%d/%d\n",
           dot / (sqrt(na) * sqrt(nb)), sqrt(na), sqrt(nb), hit, M);
    fflush(stdout);
    return 0;
}
