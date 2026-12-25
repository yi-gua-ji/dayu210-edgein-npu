// E7.6-A: board probe for StateHead-compatible 48-token audio encoder.
// Usage: e76_state_audio_probe <model.rknn> <mel400.bin> <out.bin>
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
static unsigned short f2half(float f){
    unsigned int x; memcpy(&x,&f,4);
    unsigned int s=(x>>16)&0x8000u, e=(x>>23)&0xffu, m=x&0x7fffffu;
    if(e==255) return (unsigned short)(s|0x7c00u|(m?0x200u:0));
    int ne=(int)e-127+15;
    if(ne<=0) return (unsigned short)(s|(m>>(14-ne)));
    if(ne>=31) return (unsigned short)(s|0x7c00u);
    return (unsigned short)(s|((unsigned int)ne<<10)|(m>>13));
}
static float qnt_scale(const rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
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
    size_t osz=(oa.type==RKNN_TENSOR_FLOAT16)?2:((oa.type==RKNN_TENSOR_INT8)?1:4);
    size_t imem_sz=ia.size_with_stride?ia.size_with_stride:ie*isz;
    size_t omem_sz=oa.size_with_stride?oa.size_with_stride:oe*osz;
    rknn_tensor_mem *imem=rknn_create_mem(ctx,imem_sz), *omem=rknn_create_mem(ctx,omem_sz);
    rknn_set_io_mem(ctx,imem,&ia); rknn_set_io_mem(ctx,omem,&oa);
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("missing mel\n");return 1;}
    float *mel=(float*)malloc(ie*sizeof(float));
    if(fread(mel,sizeof(float),ie,f)!=ie){printf("short mel\n");return 1;}
    fclose(f);
    if(ia.type==RKNN_TENSOR_INT8){
        float sc=qnt_scale(&ia); int zp=(ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?ia.zp:0;
        signed char *p=(signed char*)imem->virt_addr;
        for(size_t i=0;i<ie;i++){
            float v=mel[i]/sc+zp;
            p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));
        }
    } else if(isz==2){unsigned short *ip=(unsigned short*)imem->virt_addr; for(size_t i=0;i<ie;i++) ip[i]=f2half(mel[i]);}
    else memcpy(imem->virt_addr,mel,ie*sizeof(float));
    free(mel);
    double t0=now_ms();
    for(int k=0;k<3;k++) rknn_run(ctx,NULL);
    double dt=(now_ms()-t0)/3;
    float *out=(float*)malloc(oe*sizeof(float));
    if(oa.type==RKNN_TENSOR_INT8){
        float sc=qnt_scale(&oa); int zp=(oa.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?oa.zp:0;
        signed char *p=(signed char*)omem->virt_addr;
        for(size_t i=0;i<oe;i++) out[i]=(float)(p[i]-zp)*sc;
    } else if(osz==2) for(size_t i=0;i<oe;i++) out[i]=half2f(((unsigned short*)omem->virt_addr)[i]);
    else memcpy(out,omem->virt_addr,oe*4);
    f=fopen(argv[3],"wb"); fwrite(out,sizeof(float),oe,f); fclose(f);
    printf("E76-PROBE in=%zu(t=%d fmt=%d dims=[",ie,ia.type,ia.fmt);
    for(uint32_t i=0;i<ia.n_dims;i++) printf("%u%s",ia.dims[i],i+1<ia.n_dims?",":"");
    printf("] stride=%u) out=%zu(t=%d fmt=%d dims=[",ia.size_with_stride,oe,oa.type,oa.fmt);
    for(uint32_t i=0;i<oa.n_dims;i++) printf("%u%s",oa.dims[i],i+1<oa.n_dims?",":"");
    printf("] stride=%u) median_ms=%.2f\n",oa.size_with_stride,dt);
    printf("E76 first6: %.5f %.5f %.5f %.5f %.5f %.5f\n",out[0],out[1],out[2],out[3],out[4],out[5]);
    return 0;
}
