/* E10: probe LM Head shard 0 accuracy on board vs PyTorch reference. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rknn_api.h"
static float qnt_scale(const rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
}
int main(int argc,char**argv){
    if(argc<3){printf("usage: %s <shard.rknn> <h.bin>\n",argv[0]);return 1;}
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
    printf("IN type=%d qnt=%d fl=%d scale=%.6f zp=%d elems=%zu\n",ia.type,ia.qnt_type,ia.fl,ia.scale,ia.zp,ie);
    printf("OUT type=%d qnt=%d fl=%d scale=%.6f zp=%d elems=%zu\n",oa.type,oa.qnt_type,oa.fl,oa.scale,oa.zp,oe);
    rknn_tensor_mem *im=rknn_create_mem(ctx,ie*(ia.type==RKNN_TENSOR_INT8?1:2));
    rknn_tensor_mem *om=rknn_create_mem(ctx,oe*(oa.type==RKNN_TENSOR_INT8?1:2));
    rknn_set_io_mem(ctx,im,&ia); rknn_set_io_mem(ctx,om,&oa);
    float *h=(float*)malloc(ie*sizeof(float));
    FILE *f=fopen(argv[2],"rb"); if(fread(h,sizeof(float),ie,f)!=ie){printf("short\n");return 1;} fclose(f);
    float alpha = getenv("E10_ALPHA") ? atof(getenv("E10_ALPHA")) : 1.0f;
    for(size_t i=0;i<ie;i++) h[i]*=alpha;
    float isc=qnt_scale(&ia); int izp=(ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?ia.zp:0;
    if(ia.type==RKNN_TENSOR_INT8){
        signed char *p=(signed char*)im->virt_addr;
        for(size_t i=0;i<ie;i++){float v=h[i]/isc+izp;p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));}
    } else {unsigned short *p=(unsigned short*)im->virt_addr;
        for(size_t i=0;i<ie;i++){float v=h[i];uint16_t bits;memcpy(&bits,&v,2);p[i]=bits;}}
    if(rknn_run(ctx,NULL)<0){printf("run FAIL\n");return 1;}
    float osc=qnt_scale(&oa); int ozp=(oa.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?oa.zp:0;
    float *out=(float*)malloc(oe*sizeof(float));
    if(oa.type==RKNN_TENSOR_INT8){signed char *p=(signed char*)om->virt_addr;
        for(size_t i=0;i<oe;i++)out[i]=(float)(p[i]-ozp)*osc/alpha;}
    else {unsigned short *p=(unsigned short*)om->virt_addr;
        for(size_t i=0;i<oe;i++){uint16_t b=p[i];float v;memcpy(&v,&b,2);out[i]=v;}}
    int best=0; for(size_t i=1;i<oe;i++) if(out[i]>out[best])best=i;
    printf("BOARD_SHARD0_TOP local=%d vocab=%d val=%.4f\n",best,best,out[best]);
    FILE *fo=fopen("/data/local/tmp/rkllm-npu/e10_lm_s0.bin","wb");
    fwrite(out,sizeof(float),oe,fo); fclose(fo);
    return 0;
}
