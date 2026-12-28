// E8.9: exact 1-frame streaming Codec decoder (RVQ 16 codes -> 1920 PCM samples @24kHz).
// Requires half2f() from the caller. include after rknn_api.h and half2f definition.
typedef struct { rknn_context ctx; rknn_tensor_mem *im, *om; int in_e, out_e; } Codec1;
static int codec1_init(Codec1 *c, const char *path){
    memset(c, 0, sizeof(*c));
    if(rknn_init(&c->ctx, (void*)path, 0, 0, NULL) < 0) return -1;
    if(rknn_set_core_mask(c->ctx, RKNN_NPU_CORE_0) < 0) return -2;
    rknn_tensor_attr ia, oa; memset(&ia, 0, sizeof(ia)); memset(&oa, 0, sizeof(oa));
    ia.index = 0; oa.index = 0;
    rknn_query(c->ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    rknn_query(c->ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa));
    c->in_e = 16; c->out_e = 1920;
    size_t isz = ia.size_with_stride ? ia.size_with_stride : c->in_e * sizeof(int);
    size_t osz = oa.size_with_stride ? oa.size_with_stride : c->out_e * 2;
    c->im = rknn_create_mem(c->ctx, isz);
    c->om = rknn_create_mem(c->ctx, osz);
    rknn_set_io_mem(c->ctx, c->im, &ia);
    rknn_set_io_mem(c->ctx, c->om, &oa);
    return 0;
}
static void codec1_run(Codec1 *c, const int *codes16, float *pcm1920){
    memcpy(c->im->virt_addr, codes16, 16 * sizeof(int));
    rknn_run(c->ctx, NULL);
    unsigned short *op = (unsigned short*)c->om->virt_addr;
    for(int i = 0; i < c->out_e; i++) pcm1920[i] = half2f(op[i]);
}
