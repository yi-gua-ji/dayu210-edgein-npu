// Minimal RKNPU determinism probe: single RKNN subgraph, fixed INT8 input,
// bit-level output comparison across repeated rknn_run calls.
// Independent of the 24-layer runtime (no OpenMP, no session, no quant/dequant).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include "rknn_api.h"

static uint32_t fnv1a(const unsigned char *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}
static size_t tensor_bytes(const rknn_tensor_attr *a) {
    size_t n = 1;
    for (uint32_t i = 0; i < a->n_dims; i++) n *= (size_t)a->dims[i];
    int esz = (a->type == RKNN_TENSOR_INT8 || a->type == RKNN_TENSOR_UINT8) ? 1 :
              (a->type == RKNN_TENSOR_FLOAT16 ? 2 : 4);
    return n * (size_t)esz;
}

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: %s <model.rknn> [iters] [reinit:0|1] [core:0|1|2]\n", argv[0]); return 1; }
    const char *path = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 200;
    int reinit = argc > 3 ? atoi(argv[3]) : 0;
    int core = argc > 4 ? atoi(argv[4]) : 1;
    int delay_us = argc > 5 ? atoi(argv[5]) : 0;

    rknn_context ctx = 0;
    rknn_tensor_attr ia;
    rknn_tensor_attr oa[8];
    rknn_tensor_mem *imem = NULL, *omem[8];
    unsigned char *ref[8];
    size_t obytes[8];
    int n_out = 0;
    unsigned char *inbuf = NULL;
    size_t inbytes = 0;

    for (int it = 0; it < iters; it++) {
        if (it == 0 || reinit) {
            if (it > 0) {
                rknn_destroy(ctx); ctx = 0;
            }
            if (rknn_init(&ctx, (void *)path, 0, 0, NULL) < 0) { printf("rknn_init FAIL it=%d\n", it); return 1; }
            rknn_set_core_mask(ctx, core == 0 ? RKNN_NPU_CORE_0 :
                                    (core == 2 ? RKNN_NPU_CORE_AUTO :
                                     (core == 3 ? RKNN_NPU_CORE_0_1 : RKNN_NPU_CORE_0_1_2)));
            rknn_tensor_attr t;
            memset(&t, 0, sizeof(t)); t.index = 0;
            rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &t, sizeof(t));
            ia = t;
            inbytes = tensor_bytes(&ia);
            if (it == 0) {
                inbuf = (unsigned char *)malloc(inbytes);
                for (size_t k = 0; k < inbytes; k++) inbuf[k] = (unsigned char)(((k * 1103515245u + 12345u) >> 16) & 0xff);
            }
            imem = rknn_create_mem(ctx, inbytes);
            rknn_set_io_mem(ctx, imem, &ia);
            rknn_input_output_num io_num;
            memset(&io_num, 0, sizeof(io_num));
            rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
            n_out = io_num.n_output;
            if (n_out > 8) n_out = 8;
            for (int j = 0; j < n_out; j++) {
                memset(&oa[j], 0, sizeof(oa[j])); oa[j].index = j;
                rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa[j], sizeof(oa[j]));
                obytes[j] = tensor_bytes(&oa[j]);
                omem[j] = rknn_create_mem(ctx, obytes[j]);
                rknn_set_io_mem(ctx, omem[j], &oa[j]);
                if (it == 0) ref[j] = (unsigned char *)malloc(obytes[j]);
            }
            if (it == 0) {
                printf("PROBE %s in=%zu bytes (type=%d) n_out=%d", path, inbytes, ia.type, n_out);
                for (int j = 0; j < n_out; j++) printf(" out%d=%zu(t=%d)", j, obytes[j], oa[j].type);
                printf(" iters=%d reinit=%d core=%d delay_us=%d\n", iters, reinit, core, delay_us); fflush(stdout);
            }
        }
        memcpy(imem->virt_addr, inbuf, inbytes);
        int ret = rknn_run(ctx, NULL);
        if (ret != 0) { printf("rknn_run FAIL it=%d ret=%d\n", it, ret); return 2; }
        if (delay_us > 0) usleep((unsigned int)delay_us);
        int bad = 0;
        for (int j = 0; j < n_out; j++) {
            unsigned char *cur = (unsigned char *)omem[j]->virt_addr;
            if (it == 0) {
                memcpy(ref[j], cur, obytes[j]);
                printf("REF out=%d crc=%08x\n", j, fnv1a(cur, obytes[j]));
            } else {
                size_t diff = 0;
                for (size_t k = 0; k < obytes[j]; k++) if (cur[k] != ref[j][k]) diff++;
                if (diff) {
                    bad = 1;
                    printf("DIFF it=%d out=%d bytes=%zu/%zu crc=%08x ref=%08x\n",
                           it, j, diff, obytes[j], fnv1a(cur, obytes[j]), fnv1a(ref[j], obytes[j]));
                    fflush(stdout);
                }
            }
        }
    }
    printf("PROBE-DONE iters=%d reinit=%d\n", iters, reinit);
    fflush(stdout);
    return 0;
}
