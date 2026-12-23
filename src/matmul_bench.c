// E1: RKNN MatMul peak throughput benchmark on board.
// Usage: matmul_bench <model.rknn> <iters> <M> <K> <N>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 6) { printf("usage: %s model iters M K N\n", argv[0]); return 1; }
    const char *path = argv[1];
    int iters = atoi(argv[2]);
    long long M = atoll(argv[3]), K = atoll(argv[4]), N = atoll(argv[5]);

    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, (void *)path, 0, 0, NULL);
    if (ret < 0) { printf("rknn_init fail %d\n", ret); return 1; }
    rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);

    rknn_tensor_attr ia, oa;
    memset(&ia, 0, sizeof(ia)); memset(&oa, 0, sizeof(oa));
    ia.index = 0; oa.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa));
    printf("in dims=%u x %u x %u x %u type=%d | out dims=%u x %u x %u x %u type=%d\n",
           ia.dims[0], ia.dims[1], ia.dims[2], ia.dims[3], ia.type,
           oa.dims[0], oa.dims[1], oa.dims[2], oa.dims[3], oa.type);
    fflush(stdout);

    size_t n_in = M * K;
    size_t esz = (ia.type == RKNN_TENSOR_INT8) ? 1 : sizeof(float);
    size_t isz = n_in * esz;
    size_t osz = M * N * ((oa.type == RKNN_TENSOR_INT8) ? 1 : sizeof(float));
    void *ibuf = malloc(isz);
    if (ia.type == RKNN_TENSOR_INT8) {
        int8_t *p = (int8_t *)ibuf;
        for (size_t i = 0; i < n_in; i++) p[i] = (int8_t)((i % 97) - 48);
    } else {
        float *p = (float *)ibuf;
        for (size_t i = 0; i < n_in; i++) p[i] = ((float)(i % 97) - 48.0f) / 100.0f;
    }

    rknn_tensor_mem *imem = rknn_create_mem(ctx, isz);
    rknn_tensor_mem *omem = rknn_create_mem(ctx, osz);
    memcpy(imem->virt_addr, ibuf, isz);
    rknn_set_io_mem(ctx, imem, &ia);
    rknn_set_io_mem(ctx, omem, &oa);

    for (int i = 0; i < 3; i++) {
        ret = rknn_run(ctx, NULL);
        if (ret != 0) { printf("warmup run fail %d\n", ret); return 1; }
    }
    double t0 = now_ms();
    for (int i = 0; i < iters; i++) {
        ret = rknn_run(ctx, NULL);
        if (ret != 0) { printf("run fail %d at %d\n", ret, i); return 1; }
    }
    double dt = now_ms() - t0;
    double avg = dt / iters;
    double gflops = 2.0 * M * K * N / 1e9;
    printf("RESULT %s: iters=%d avg=%.3f ms  %.1f GFLOP  %.1f GFLOP/s  %.3f TOPS\n",
           path, iters, avg, gflops, gflops / (avg / 1000.0), gflops / (avg / 1000.0) / 1000.0);
    fflush(stdout);
    rknn_destroy_mem(ctx, imem);
    rknn_destroy_mem(ctx, omem);
    rknn_destroy(ctx);
    free(ibuf);
    return 0;
}
