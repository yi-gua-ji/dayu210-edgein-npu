// E8.3: board probe for RVQ Codec decoder (FP16 RKNN).
// Usage: e83_codec_probe <edgein_codec_fp16.rknn> <e83_codes_i32.bin> <out_pcm.bin>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "rknn_api.h"
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static float half2f(unsigned short h){
    unsigned int s=(h&0x8000u)<<16,e=(h>>10)&0x1fu,m=h&0x3ffu,o;
    if(e==0){if(!m)o=s;else{float x=ldexpf((float)m,-24);if(s)x=-x;return x;}}
    else if(e==31)o=s|0x7f800000u|(m<<13);
    else o=s|((e+112)<<23)|(m<<13);
    float r;memcpy(&r,&o,4);return r;
}
int main(int argc,char**argv){
    if(argc<4)return 1;
    rknn_context ctx=0;
    if(rknn_init(&ctx,argv[1],0,0,NULL)<0){printf("init FAIL\n");return 1;}
    rknn_set_core_mask(ctx,RKNN_NPU_CORE_0);
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(ctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia));
    rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa));
    size_t ie=1,oe=1;
    for(uint32_t i=0;i<ia.n_dims;i++) ie*=ia.dims[i];
    for(uint32_t i=0;i<oa.n_dims;i++) oe*=oa.dims[i];
    size_t isz=(ia.type==RKNN_TENSOR_FLOAT16)?2:((ia.type==RKNN_TENSOR_INT8)?1:4);
    size_t osz=(oa.type==RKNN_TENSOR_FLOAT16)?2:4;
    size_t imem_sz=ia.size_with_stride?ia.size_with_stride:ie*isz;
    size_t omem_sz=oa.size_with_stride?oa.size_with_stride:oe*osz;
    rknn_tensor_mem *imem=rknn_create_mem(ctx,imem_sz), *omem=rknn_create_mem(ctx,omem_sz);
    rknn_set_io_mem(ctx,imem,&ia); rknn_set_io_mem(ctx,omem,&oa);
    printf("E83-ATTR in type=%d fmt=%d stride=%u qnt=%d fl=%d scale=%.6f zp=%d | out type=%d fmt=%d stride=%u qnt=%d fl=%d scale=%.6f zp=%d\n",
           ia.type,ia.fmt,ia.size_with_stride,ia.qnt_type,ia.fl,ia.scale,ia.zp,
           oa.type,oa.fmt,oa.size_with_stride,oa.qnt_type,oa.fl,oa.scale,oa.zp);
    fflush(stdout);
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("missing codes\n");return 1;}
    int32_t *codes=(int32_t*)malloc(ie*sizeof(int32_t));
    if(fread(codes,sizeof(int32_t),ie,f)!=ie){printf("short codes\n");return 1;}
    fclose(f);
    if(ia.type==RKNN_TENSOR_INT32 || isz==4) memcpy(imem->virt_addr,codes,ie*sizeof(int32_t));
    else {printf("unexpected input type=%d (isz=%zu imem_sz=%zu)\n",ia.type,isz,imem_sz);return 1;}
    free(codes);
    double t0=now_ms();
    for(int k=0;k<3;k++) rknn_run(ctx,NULL);
    double dt=(now_ms()-t0)/3;
    float *out=(float*)malloc(oe*sizeof(float));
    if(oa.type==RKNN_TENSOR_INT8){
        float sc=(oa.scale>0)?oa.scale:ldexpf(1.0f,-oa.fl); int zp=oa.zp;
        signed char *p=(signed char*)omem->virt_addr;
        for(size_t i=0;i<oe;i++) out[i]=(float)(p[i]-zp)*sc;
    } else if(osz==2) for(size_t i=0;i<oe;i++) out[i]=half2f(((unsigned short*)omem->virt_addr)[i]);
    else memcpy(out,omem->virt_addr,oe*4);
    f=fopen(argv[3],"wb"); fwrite(out,sizeof(float),oe,f); fclose(f);
    printf("E83-PROBE in=%zu(t=%d fmt=%d stride=%u) out=%zu(t=%d fmt=%d stride=%u) median_ms=%.2f\n",
           ie,ia.type,ia.fmt,ia.size_with_stride,oe,oa.type,oa.fmt,oa.size_with_stride,dt);
    printf("E83 first6: %.5f %.5f %.5f %.5f %.5f %.5f\n",out[0],out[1],out[2],out[3],out[4],out[5]);
    return 0;
}
