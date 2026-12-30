// Test whether large heap allocation before rknn_init breaks model loading.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_api.h"
int main(int argc, char **argv) {
    int mb = argc > 2 ? atoi(argv[2]) : 0;
    if (mb > 0) {
        for (int i = 0; i < mb; i++) {
            char *p = (char*)malloc(1024*1024);
            memset(p, 1, 1024*1024);
        }
        printf("allocated %d MB\n", mb); fflush(stdout);
    }
    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, argv[1], 0, 0, NULL);
    printf("rknn_init ret=%d\n", ret); fflush(stdout);
    if (ret == 0) rknn_destroy(ctx);
    return ret == 0 ? 0 : 2;
}
