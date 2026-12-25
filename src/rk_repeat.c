// E7.1.1: RKNPU determinism probe (minimal single-subgraph reproduction).
// Isolates RKNPU 0.9.8 silent numerical drift from the 24-layer runtime:
//   IO modes: 0=zero-copy rknn_set_io_mem, 1=zero-copy + explicit rknn_mem_sync,
//             2=normal rknn_inputs_set / rknn_outputs_get
//   Core masks: 0=CORE_0, 1=CORE_1, 2=CORE_2, 3=CORE_0_1, 4=CORE_0_1_2, 5=AUTO
// Usage: rk_repeat_e71 <model.rknn> [iters] [io:0|1|2] [core:0..5] [reinit:0|1] [delay_us]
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
static size_t elem_bytes(rknn_tensor_type t) {
    return (t == RKNN_TENSOR_INT8 || t == RKNN_TENSOR_UINT8) ? 1 :
           (t == RKNN_TENSOR_FLOAT16 ? 2 : 4);
}
static size_t tensor_bytes(const rknn_tensor_attr *a, int use_stride) {
    size_t n = 1;
    for (uint32_t i = 0; i < a->n_dims; i++) n *= (size_t)a->dims[i];
    return (use_stride && a->size_with_stride) ? (size_t)a->size_with_stride : n * elem_bytes(a->type);
}
static const char *core_name(int c) {
    static const char *names[] = {"CORE_0", "CORE_1", "CORE_2", "CORE_0_1", "CORE_0_1_2", "AUTO"};
    return (c >= 0 && c <= 5) ? names[c] : "UNKNOWN";
}
static rknn_core_mask core_mask(int c) {
    switch (c) {
        case 0: return RKNN_NPU_CORE_0;
        case 1: return RKNN_NPU_CORE_1;
        case 2: return RKNN_NPU_CORE_2;
        case 3: return RKNN_NPU_CORE_0_1;
        case 4: return RKNN_NPU_CORE_0_1_2;
        default: return RKNN_NPU_CORE_AUTO;
    }
}
#define CHECK(call, name) do { int _r = (call); if (_r != 0) { \
    printf("API-FAIL %s ret=%d line=%d\n", name, _r, __LINE__); fflush(stdout); return 2; } } while (0)

static rknn_context ctx = 0;
static rknn_tensor_attr ia, oa[8];
static rknn_tensor_mem *imem = NULL, *omem[8];
static unsigned char *ref[8], *outbuf[8], *inbuf = NULL;
static size_t inbytes = 0, obytes[8];
static rknn_input rin[1];
static rknn_output rout[8];
static int n_out = 0;

static void release_ctx(void) {
    if (ctx) { rknn_destroy(ctx); ctx = 0; }
    imem = NULL; memset(omem, 0, sizeof(omem));
}
static int setup(const char *path, int io_mode, int core, int it) {
    release_ctx();
    CHECK(rknn_init(&ctx, (void *)path, 0, 0, NULL), "rknn_init");
    CHECK(rknn_set_core_mask(ctx, core_mask(core)), "rknn_set_core_mask");
    memset(&ia, 0, sizeof(ia)); ia.index = 0;
    CHECK(rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia)), "QUERY_INPUT_ATTR");
    inbytes = tensor_bytes(&ia, io_mode == 2 ? 0 : 1);
    if (it == 0) {
        inbuf = (unsigned char *)malloc(inbytes);
        for (size_t k = 0; k < inbytes; k++)
            inbuf[k] = (unsigned char)(((k * 1103515245u + 12345u) >> 16) & 0xff);
        printf("PROBE %s io=%d core=%s in=%zu(type=%d fmt=%d stride=%u) ",
               path, io_mode, core_name(core), inbytes, ia.type, ia.fmt, ia.size_with_stride);
    }
    rknn_input_output_num io_num;
    memset(&io_num, 0, sizeof(io_num));
    CHECK(rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num)), "QUERY_IN_OUT_NUM");
    n_out = io_num.n_output > 8 ? 8 : io_num.n_output;
    for (int j = 0; j < n_out; j++) {
        memset(&oa[j], 0, sizeof(oa[j])); oa[j].index = j;
        CHECK(rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa[j], sizeof(oa[j])), "QUERY_OUTPUT_ATTR");
        obytes[j] = tensor_bytes(&oa[j], io_mode == 2 ? 0 : 1);
        if (it == 0) {
            ref[j] = (unsigned char *)malloc(obytes[j]);
            outbuf[j] = (unsigned char *)malloc(obytes[j]);
            printf("out%d=%zu(t=%d fmt=%d stride=%u) ", j, obytes[j], oa[j].type, oa[j].fmt, oa[j].size_with_stride);
        }
        if (io_mode != 2) {
            omem[j] = rknn_create_mem(ctx, obytes[j]);
            if (!omem[j]) { printf("create_mem out%d FAIL\n", j); return 2; }
            CHECK(rknn_set_io_mem(ctx, omem[j], &oa[j]), "set_io_mem_out");
        }
    }
    if (io_mode != 2) {
        imem = rknn_create_mem(ctx, inbytes);
        if (!imem) { printf("create_mem in FAIL\n"); return 2; }
        CHECK(rknn_set_io_mem(ctx, imem, &ia), "set_io_mem_in");
    } else {
        memset(rin, 0, sizeof(rin));
        rin[0].index = 0; rin[0].buf = inbuf;
        rin[0].size = (uint32_t)inbytes; rin[0].pass_through = 1;
        rin[0].type = ia.type; rin[0].fmt = ia.fmt;
        for (int j = 0; j < n_out; j++) {
            memset(&rout[j], 0, sizeof(rout[j]));
            rout[j].index = j; rout[j].want_float = 0;
            rout[j].is_prealloc = 1; rout[j].buf = outbuf[j]; rout[j].size = (uint32_t)obytes[j];
        }
    }
    if (it == 0) { printf("iters=%d reinit=%d delay_us=%d\n", 0, 0, 0); fflush(stdout); }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        printf("usage: %s <model.rknn> [iters] [io:0|1|2] [core:0..5] [reinit:0|1] [delay_us]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int iters = argc > 2 ? atoi(argv[2]) : 200;
    int io_mode = argc > 3 ? atoi(argv[3]) : 0;
    int core = argc > 4 ? atoi(argv[4]) : 0;
    int reinit = argc > 5 ? atoi(argv[5]) : 0;
    int delay_us = argc > 6 ? atoi(argv[6]) : 0;
    if (io_mode < 0 || io_mode > 2 || core < 0 || core > 5) return 1;

    int bad = 0, first_bad = -1, first_out = -1, first_off = -1;
    int max_byte_diff = 0, max_i8_diff = 0, first_i8_diff = 0;
    for (int it = 0; it < iters; it++) {
        if (it == 0 || reinit) {
            if (setup(path, io_mode, core, it)) return 2;
            if (it == 0) printf("PROBE-CFG iters=%d reinit=%d delay_us=%d\n", iters, reinit, delay_us);
        }
        if (io_mode == 2) {
            CHECK(rknn_inputs_set(ctx, 1, rin), "rknn_inputs_set");
            CHECK(rknn_run(ctx, NULL), "rknn_run");
            CHECK(rknn_outputs_get(ctx, n_out, rout, NULL), "rknn_outputs_get");
        } else {
            memcpy(imem->virt_addr, inbuf, inbytes);
            if (io_mode == 1) CHECK(rknn_mem_sync(ctx, imem, RKNN_MEMORY_SYNC_TO_DEVICE), "mem_sync_to_dev");
            CHECK(rknn_run(ctx, NULL), "rknn_run");
            if (io_mode == 1) for (int j = 0; j < n_out; j++)
                CHECK(rknn_mem_sync(ctx, omem[j], RKNN_MEMORY_SYNC_FROM_DEVICE), "mem_sync_from_dev");
        }
        if (delay_us > 0) usleep((unsigned int)delay_us);
        int bad_it = 0;
        for (int j = 0; j < n_out; j++) {
            unsigned char *cur = (io_mode == 2) ? outbuf[j] : (unsigned char *)omem[j]->virt_addr;
            if (it == 0) {
                memcpy(ref[j], cur, obytes[j]);
                printf("REF out=%d crc=%08x\n", j, fnv1a(cur, obytes[j]));
            } else {
                int diff = 0, first_k = -1, loc_bd = 0, loc_sd = 0;
                for (size_t k = 0; k < obytes[j]; k++) {
                    int bd = (int)cur[k] - (int)ref[j][k];
                    if (bd != 0) {
                        diff++;
                        if (first_k < 0) first_k = (int)k;
                        int abd = bd < 0 ? -bd : bd;
                        if (abd > loc_bd) loc_bd = abd;
                        int sd = (int)(int8_t)cur[k] - (int)(int8_t)ref[j][k];
                        int asd = sd < 0 ? -sd : sd;
                        if (asd > loc_sd) loc_sd = asd;
                    }
                }
                if (diff) {
                    bad_it = 1;
                    if (first_bad < 0) {
                        first_bad = it; first_out = j; first_off = first_k;
                        int sd0 = (int)(int8_t)cur[first_k] - (int)(int8_t)ref[j][first_k];
                        first_i8_diff = sd0 < 0 ? -sd0 : sd0;
                    }
                    if (loc_bd > max_byte_diff) max_byte_diff = loc_bd;
                    if (loc_sd > max_i8_diff) max_i8_diff = loc_sd;
                    printf("DIFF it=%d out=%d bytes=%d/%zu first_off=%d byte_max=%d signed_i8_max=%d crc=%08x ref=%08x\n",
                           it, j, diff, obytes[j], first_k, loc_bd, loc_sd,
                           fnv1a(cur, obytes[j]), fnv1a(ref[j], obytes[j]));
                    fflush(stdout);
                }
            }
        }
        if (io_mode == 2) CHECK(rknn_outputs_release(ctx, n_out, rout), "rknn_outputs_release");
        if (bad_it) bad++;
    }
    release_ctx();
    printf("SUMMARY io=%d core=%s iters=%d bad_iters=%d first_bad=%d first_out=%d first_off=%d "
           "first_signed_i8_diff=%d max_signed_i8_diff=%d max_byte_diff=%d\n",
           io_mode, core_name(core), iters, bad, first_bad, first_out, first_off,
           first_i8_diff, max_i8_diff, max_byte_diff);
    fflush(stdout);
    return 0;
}
