// E8.9/E8.10: N-frame streaming Codec decoder (N*16 int32 codes -> N*1920 PCM @24kHz).
// Requires half2f() from the caller. Include after rknn_api.h and half2f definition.
typedef struct { rknn_context ctx; rknn_tensor_mem *im, *om; int frames; } CodecN;
static rknn_core_mask codec_core_mask(int c){
    switch(c){case 0:return RKNN_NPU_CORE_0;case 1:return RKNN_NPU_CORE_1;
              case 2:return RKNN_NPU_CORE_2;case 3:return RKNN_NPU_CORE_0_1;
              default:return RKNN_NPU_CORE_0_1_2;}
}
static int codecn_init(CodecN *c, const char *path, int frames, int core){
    memset(c, 0, sizeof(*c)); c->frames = frames;
    if(rknn_init(&c->ctx, (void*)path, 0, 0, NULL) < 0) return -1;
    if(rknn_set_core_mask(c->ctx, codec_core_mask(core)) < 0) return -2;
    rknn_tensor_attr ia, oa; memset(&ia, 0, sizeof(ia)); memset(&oa, 0, sizeof(oa));
    ia.index = 0; oa.index = 0;
    rknn_query(c->ctx, RKNN_QUERY_INPUT_ATTR, &ia, sizeof(ia));
    rknn_query(c->ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa));
    size_t isz = ia.size_with_stride ? ia.size_with_stride : (size_t)frames * 16 * sizeof(int);
    size_t osz = oa.size_with_stride ? oa.size_with_stride : (size_t)frames * 1920 * 2;
    c->im = rknn_create_mem(c->ctx, isz);
    c->om = rknn_create_mem(c->ctx, osz);
    rknn_set_io_mem(c->ctx, c->im, &ia);
    rknn_set_io_mem(c->ctx, c->om, &oa);
    return 0;
}
static void codecn_run(CodecN *c, const int *codes, float *pcm){
    memcpy(c->im->virt_addr, codes, (size_t)c->frames * 16 * sizeof(int));
    rknn_run(c->ctx, NULL);
    unsigned short *op = (unsigned short*)c->om->virt_addr;
    int n = c->frames * 1920;
    for(int i = 0; i < n; i++) pcm[i] = half2f(op[i]);
}
