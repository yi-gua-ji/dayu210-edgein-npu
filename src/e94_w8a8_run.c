// Minimal W8A8 RKNN run probe: <model.rknn>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_api.h"
int main(int argc, char **argv) {
    rknn_context ctx = 0;
    int ret = rknn_init(&ctx, argv[1], 0, 0, NULL);
    printf("init ret=%d\n", ret); fflush(stdout);
    if (ret) return 1;
    ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0);
    printf("core_mask ret=%d\n", ret); fflush(stdout);
    rknn_tensor_attr ia, oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa));
    size_t ie=1, oe=1;
    for(uint32_t i=0;i<ia.n_dims;i++) ie*=ia.dims[i];
    for(uint32_t i=0;i<oa.n_dims;i++) oe*=oa.dims[i];
    printf("in dims=%u type=%d elems=%zu | out dims=%u type=%d elems=%zu\n",
           ia.n_dims, ia.type, ie, oa.n_dims, oa.type, oe); fflush(stdout);
    rknn_tensor_mem *im = rknn_create_mem(ctx, ie);
    rknn_tensor_mem *om = rknn_create_mem(ctx, oe);
    printf("mem im=%p om=%p\n", (void*)im, (void*)om); fflush(stdout);
    rknn_set_io_mem(ctx, im, &ia);
    rknn_set_io_mem(ctx, om, &oa);
    memset(im->virt_addr, 0, ie);
    ret = rknn_run(ctx, NULL);
    printf("rknn_run ret=%d\n", ret); fflush(stdout);
    rknn_destroy(ctx);
    return ret;
}
