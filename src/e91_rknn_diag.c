// Minimal RKNN init diagnosis: <model.rknn>
// Tries path mode first, then buffer mode (reads whole file into RAM).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_api.h"
static void query_info(rknn_context ctx) {
    rknn_sdk_version ver; memset(&ver, 0, sizeof(ver));
    int r1 = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    printf("sdk_query ret=%d api=%s drv=%s\n", r1, ver.api_version, ver.drv_version);
    rknn_tensor_attr ia; memset(&ia, 0, sizeof(ia)); ia.index = 0;
    int r2 = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    printf("input_attr ret=%d n_dims=%u type=%d\n", r2, ia.n_dims, ia.type);
}
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    rknn_context ctx = 0;
    int ret = -1;
    if (!getenv("DIAG_BUFFER")) {
        printf("=== PATH MODE ===\n"); fflush(stdout);
        ret = rknn_init(&ctx, argv[1], 0, 0, NULL);
        printf("path rknn_init ret=%d ctx=%llu\n", ret, (unsigned long long)ctx); fflush(stdout);
        if (ret == 0) { query_info(ctx); rknn_destroy(ctx); return 0; }
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { printf("fopen FAIL\n"); return 3; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = (unsigned char*)malloc(sz);
    if (fread(buf, 1, sz, f) != (size_t)sz) { printf("fread FAIL\n"); return 4; }
    fclose(f);
    printf("=== BUFFER MODE size=%ld ===\n", sz); fflush(stdout);
    ctx = 0;
    ret = rknn_init(&ctx, buf, (uint32_t)sz, 0, NULL);
    printf("buffer rknn_init ret=%d ctx=%llu\n", ret, (unsigned long long)ctx); fflush(stdout);
    if (ret == 0) { query_info(ctx); rknn_destroy(ctx); }
    free(buf);
    return ret == 0 ? 0 : 2;
}
