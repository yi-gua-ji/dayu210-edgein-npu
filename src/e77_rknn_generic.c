// Generic single-input RKNN runner: <model.rknn> <in.bin> <out.bin>
// Input/Output raw float32; handles FP32/FP16/INT8 tensor types and size_with_stride.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rknn_api.h"
static float half2f(unsigned short h){
    unsigned int s=(h&0x8000u)<<16,e=(h>>10)&0x1fu,m=h&0x3ffu,o;
    if(e==0){if(!m)o=s;else{float x=ldexpf((float)m,-24);if(s)x=-x;return x;}}
    else if(e==31)o=s|0x7f800000u|(m<<13);
    else o=s|((e+112)<<23)|(m<<13);
    float r;memcpy(&r,&o,4);return r;
}
static unsigned short f2half(float f){
    unsigned int x;memcpy(&x,&f,4);
    unsigned int s=(x>>16)&0x8000u,e=(x>>23)&0xffu,m=x&0x7fffffu;
    if(e==255)return (unsigned short)(s|0x7c00u|(m?0x200u:0));
    int ne=(int)e-127+15;
    if(ne<=0)return (unsigned short)(s|(m>>(14-ne)));
    if(ne>=31)return (unsigned short)(s|0x7c00u);
    return (unsigned short)(s|((unsigned int)ne<<10)|(m>>13));
}
static float qscale(const rknn_tensor_attr *a){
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
    size_t ims=ia.size_with_stride?ia.size_with_stride:ie*isz;
    size_t oms=oa.size_with_stride?oa.size_with_stride:oe*osz;
    rknn_tensor_mem *imem=rknn_create_mem(ctx,ims), *omem=rknn_create_mem(ctx,oms);
    rknn_set_io_mem(ctx,imem,&ia); rknn_set_io_mem(ctx,omem,&oa);
    float *in=(float*)malloc(ie*sizeof(float));
    FILE *f=fopen(argv[2],"rb");
    if(!f || fread(in,sizeof(float),ie,f)!=ie){printf("read in FAIL\n");return 1;}
    fclose(f);
    if(ia.type==RKNN_TENSOR_INT8){
        float sc=qscale(&ia); int zp=(ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?ia.zp:0;
        signed char *p=(signed char*)imem->virt_addr;
        for(size_t i=0;i<ie;i++){float v=in[i]/sc+zp;p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));}
    } else if(isz==2){unsigned short *p=(unsigned short*)imem->virt_addr;for(size_t i=0;i<ie;i++)p[i]=f2half(in[i]);}
    else memcpy(imem->virt_addr,in,ie*sizeof(float));
    free(in);
    rknn_run(ctx,NULL);
    float *out=(float*)malloc(oe*sizeof(float));
    if(oa.type==RKNN_TENSOR_INT8){
        float sc=qscale(&oa); int zp=(oa.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?oa.zp:0;
        signed char *p=(signed char*)omem->virt_addr;
        for(size_t i=0;i<oe;i++)out[i]=(float)(p[i]-zp)*sc;
    } else if(osz==2){unsigned short *p=(unsigned short*)omem->virt_addr;for(size_t i=0;i<oe;i++)out[i]=half2f(p[i]);}
    else memcpy(out,omem->virt_addr,oe*sizeof(float));
    f=fopen(argv[3],"wb"); fwrite(out,sizeof(float),oe,f); fclose(f);
    printf("GENERIC in=%zu(t=%d) out=%zu(t=%d)\n",ie,ia.type,oe,oa.type);
    return 0;
}
