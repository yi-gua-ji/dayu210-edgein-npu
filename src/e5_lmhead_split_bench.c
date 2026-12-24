// E5.1b: 8-shard LM Head W8A8 accuracy + latency probe on DAYU210
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "rknn_api.h"

#define M 64
#define HID 2048
#define NSPLIT 8
#define CHUNK 31040
#define VOCAB 248320
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec*1000.0 + ts.tv_nsec/1e6; }
static float qnt_scale(const rknn_tensor_attr *a) {
    if (a->qnt_type == RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f, -a->fl);
    if (a->qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale > 0) return a->scale;
    return 1.0f / 64.0f;
}
static int cmp_double(const void *a, const void *b) { double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
typedef struct {
    rknn_context ctx; rknn_tensor_mem *imem, *omem;
    rknn_tensor_attr ia, oa; float isc, osc; int izp, ozp;
} Shard;

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: %s <dir> [core0:0|1]\n", argv[0]); return 1; }
    const char *dir = argv[1];
    int core0 = (argc > 2) ? atoi(argv[2]) : 1;
    int nsplit = (argc > 3) ? atoi(argv[3]) : NSPLIT;
    int chunk = VOCAB / nsplit;
    char p[512], tag[32];
    snprintf(tag, sizeof(tag), nsplit == 8 ? "" : "n%d_", nsplit);
    Shard *S = (Shard *)calloc(nsplit, sizeof(Shard));
    for (int k = 0; k < nsplit; k++) {
        snprintf(p, sizeof(p), "%s/lm_head_%ss%d_w8a8.rknn", dir, tag, k);
        if (rknn_init(&S[k].ctx, p, 0, 0, NULL) < 0) { printf("rknn_init FAIL %d\n", k); return 1; }
        rknn_set_core_mask(S[k].ctx, core0 ? RKNN_NPU_CORE_0 : RKNN_NPU_CORE_0_1_2);
        S[k].ia.index = 0; rknn_query(S[k].ctx, RKNN_QUERY_INPUT_ATTR, &S[k].ia, sizeof(rknn_tensor_attr));
        S[k].oa.index = 0; rknn_query(S[k].ctx, RKNN_QUERY_OUTPUT_ATTR, &S[k].oa, sizeof(rknn_tensor_attr));
        S[k].isc = qnt_scale(&S[k].ia); S[k].izp = (S[k].ia.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? S[k].ia.zp : 0;
        S[k].osc = qnt_scale(&S[k].oa); S[k].ozp = (S[k].oa.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) ? S[k].oa.zp : 0;
        S[k].imem = rknn_create_mem(S[k].ctx, M * HID);
        S[k].omem = rknn_create_mem(S[k].ctx, M * chunk);
        rknn_set_io_mem(S[k].ctx, S[k].imem, &S[k].ia);
        rknn_set_io_mem(S[k].ctx, S[k].omem, &S[k].oa);
    }
    printf("LOADED %d shards core0=%d out(t=%d q=%d sc=%.6g zp=%d)\n",
           nsplit, core0, S[0].oa.type, S[0].oa.qnt_type, S[0].osc, S[0].ozp); fflush(stdout);

    float *in_f = (float *)malloc(M * HID * sizeof(float));
    float *ref = (float *)malloc((size_t)M * VOCAB * sizeof(float));
    int32_t *ref_top1 = (int32_t *)malloc(M * sizeof(int32_t));
    snprintf(p, sizeof(p), "%s/ref_final.bin", dir);
    FILE *f = fopen(p, "rb"); if (!f) { printf("missing ref_final\n"); return 1; }
    fread(in_f, sizeof(float), M * HID, f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_logits.bin", dir);
    f = fopen(p, "rb"); if (!f) { printf("missing ref_logits\n"); return 1; }
    fread(ref, sizeof(float), (size_t)M * VOCAB, f); fclose(f);
    snprintf(p, sizeof(p), "%s/ref_top1.bin", dir);
    f = fopen(p, "rb"); if (!f) { printf("missing ref_top1\n"); return 1; }
    fread(ref_top1, sizeof(int32_t), M, f); fclose(f);

    for (int k = 0; k < nsplit; k++) {
        signed char *ip = (signed char *)S[k].imem->virt_addr;
        for (size_t i = 0; i < M * HID; i++) {
            float v = in_f[i] / S[k].isc + S[k].izp;
            ip[i] = (signed char)(v > 127 ? 127 : v < -128 ? -128 : (int)(v >= 0 ? v + 0.5f : v - 0.5f));
        }
    }

    double times[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int k = 0; k < nsplit; k++) {
            int ret = rknn_run(S[k].ctx, NULL);
            if (ret != 0) { printf("rknn_run FAIL shard=%d ret=%d\n", k, ret); return 2; }
        }
        times[r] = now_ms() - t0;
    }
    qsort(times, 5, sizeof(double), cmp_double);
    printf("LATENCY median=%.2f ms  min=%.2f max=%.2f\n", times[2], times[0], times[4]);

    // last run outputs still in omem; score accuracy
    int best_idx[M]; float best_val[M];
    for (int t = 0; t < M; t++) { best_val[t] = -1e30f; best_idx[t] = -1; }
    double dot = 0, na = 0, nb = 0;
    for (int k = 0; k < nsplit; k++) {
        signed char *op = (signed char *)S[k].omem->virt_addr;
        for (int t = 0; t < M; t++) for (int v = 0; v < chunk; v++) {
            int gv = k * chunk + v;
            float val = (S[k].oa.type == RKNN_TENSOR_INT8) ? (float)(op[t*chunk+v] - S[k].ozp) * S[k].osc
                      : ((float *)S[k].omem->virt_addr)[t*chunk+v];
            float rf = ref[(size_t)t*VOCAB + gv];
            dot += (double)val * rf; na += (double)val * val; nb += (double)rf * rf;
            if (val > best_val[t]) { best_val[t] = val; best_idx[t] = gv; }
        }
    }
    int hit = 0; for (int t = 0; t < M; t++) if (best_idx[t] == ref_top1[t]) hit++;
    printf("LMHEAD-SPLIT RESULT: logits_cos=%.6f  norm=%.4f ref=%.4f  top1=%d/%d\n",
           dot / (sqrt(na) * sqrt(nb)), sqrt(na), sqrt(nb), hit, M);
    fflush(stdout);
    return 0;
}
