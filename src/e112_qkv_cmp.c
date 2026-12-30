/* E11.2: compare M=16 vs M=1 L00_qkv W8A8 subgraphs on identical rows. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "rknn_api.h"

typedef struct { rknn_context ctx; rknn_tensor_mem *im,*om[4]; rknn_tensor_attr ia,oa[4]; } RK;
static float qscale(rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
}
static float half2f(unsigned short h){
    unsigned int u=(unsigned int)h<<16, s=u&0x80000000u, e=(u>>23)&0xffu, m=u&0x7fffffu;
    if(e==0) return 0.0f;
    if(e==255) return m?0.0f:(s?-1e30f:1e30f);
    float v=ldexpf((float)(m|0x800000u),(int)e-150);
    return s?-v:v;
}
static unsigned short f2half(float y){
    unsigned int u; memcpy(&u,&y,4);
    unsigned int s=(u>>16)&0x8000u, e=((u>>23)&0xffu)-112, m=u&0x7fffffu;
    return (unsigned short)(s|(e<<10)|(m>>13));
}
static int load(RK *r,const char *p,int M){
    memset(r,0,sizeof(*r));
    if(rknn_init(&r->ctx,(void*)p,0,0,NULL)<0) return 1;
    rknn_set_core_mask(r->ctx,RKNN_NPU_CORE_0);
    memset(&r->ia,0,sizeof(r->ia)); r->ia.index=0;
    rknn_query(r->ctx,RKNN_QUERY_INPUT_ATTR,&r->ia,sizeof(r->ia));
    size_t isz=r->ia.size_with_stride?r->ia.size_with_stride:(size_t)M*2048*2;
    r->im=rknn_create_mem(r->ctx,isz);
    int ri=rknn_set_io_mem(r->ctx,r->im,&r->ia);
    printf("  set_in_mem ret=%d dims=%d",ri,r->ia.n_dims);
    for(int j=0;j<r->ia.n_dims;j++) printf(",%d",r->ia.dims[j]);
    printf(" type=%d q=%d sz=%zu\n",r->ia.type,r->ia.qnt_type,isz);
    for(int i=0;i<4;i++){
        memset(&r->oa[i],0,sizeof(r->oa[i])); r->oa[i].index=i;
        rknn_query(r->ctx,RKNN_QUERY_OUTPUT_ATTR,&r->oa[i],sizeof(r->oa[i]));
        size_t n=1; for(int j=0;j<r->oa[i].n_dims;j++) n*=r->oa[i].dims[j];
        size_t osz=r->oa[i].size_with_stride?r->oa[i].size_with_stride:n*2;
        r->om[i]=rknn_create_mem(r->ctx,osz);
        int ro=rknn_set_io_mem(r->ctx,r->om[i],&r->oa[i]);
        printf("  set_out_mem[%d] ret=%d n=%zu sz=%zu type=%d q=%d\n",i,ro,n,osz,r->oa[i].type,r->oa[i].qnt_type);
    }
    return 0;
}
static void set_in(RK *r,const float *x,int row){
    float sc=qscale(&r->ia); int zp=(r->ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->ia.zp:0;
    if(r->ia.type==RKNN_TENSOR_INT8){
        signed char *p=(signed char*)r->im->virt_addr;
        for(int d=0;d<2048;d++){float v=roundf(x[d]/sc)+zp; p[row*2048+d]=(signed char)(v<-128?-128:(v>127?127:v));}
    }else if(r->ia.type==RKNN_TENSOR_FLOAT16){
        unsigned short *h=(unsigned short*)r->im->virt_addr;
        for(int d=0;d<2048;d++) h[row*2048+d]=f2half(x[d]);
    }else memcpy((float*)r->im->virt_addr+row*2048,x,2048*4);
}
static void decode(RK *r,int out,float *dst){
    size_t n=1; for(int j=0;j<r->oa[out].n_dims;j++) n*=r->oa[out].dims[j];
    if(r->oa[out].type==RKNN_TENSOR_INT8){
        float sc=qscale(&r->oa[out]); int zp=(r->oa[out].qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->oa[out].zp:0;
        signed char *p=(signed char*)r->om[out]->virt_addr;
        for(size_t i=0;i<n;i++) dst[i]=(float)(p[i]-zp)*sc;
    }else if(r->oa[out].type==RKNN_TENSOR_FLOAT16){
        unsigned short *p=(unsigned short*)r->om[out]->virt_addr;
        for(size_t i=0;i<n;i++) dst[i]=half2f(p[i]);
    }else memcpy(dst,r->om[out]->virt_addr,n*4);
}
int main(int argc,char**argv){
    if(argc<4){printf("usage: %s <m16_qkv.rknn> <m1_qkv.rknn> <input16x2048.bin>\n",argv[0]);return 1;}
    float *x=(float*)malloc(16*2048*4);
    FILE *f=fopen(argv[3],"rb"); if(!f||fread(x,4,16*2048,f)!=16*2048){printf("in FAIL\n");return 1;} fclose(f);
    RK r16,r1;
    if(load(&r16,argv[1],16)||load(&r1,argv[2],1)){printf("load FAIL\n");return 1;}
    printf("ATTR16 in t=%d q=%d fl=%d sc=%.6f zp=%d | ATTR1 in t=%d q=%d fl=%d sc=%.6f zp=%d\n",
           r16.ia.type,r16.ia.qnt_type,r16.ia.fl,r16.ia.scale,r16.ia.zp,
           r1.ia.type,r1.ia.qnt_type,r1.ia.fl,r1.ia.scale,r1.ia.zp);
    for(int o=0;o<4;o++)
        printf("ATTR16 out%d t=%d q=%d fl=%d sc=%.6f zp=%d | ATTR1 sc=%.6f zp=%d\n",
               o,r16.oa[o].type,r16.oa[o].qnt_type,r16.oa[o].fl,r16.oa[o].scale,r16.oa[o].zp,
               r1.oa[o].scale,r1.oa[o].zp);
    size_t n[4]={16,16,6144,2048};
    float *a16[4]; for(int o=0;o<4;o++) a16[o]=(float*)malloc(16*n[o]*4);
    float *a1[4];  for(int o=0;o<4;o++) a1[o]=(float*)malloc(n[o]*4);
    for(int row=0;row<16;row++) set_in(&r16,x,row);
    printf("RUN16 ret=%d\n",rknn_run(r16.ctx,NULL));
    for(int o=0;o<4;o++){rknn_mem_sync(r16.ctx,r16.om[o],RKNN_MEMORY_SYNC_FROM_DEVICE);decode(&r16,o,a16[o]);}
    printf("RAW16 out2 first8="); {signed char *p=(signed char*)r16.om[2]->virt_addr; for(int k=0;k<8;k++) printf("%d ",p[k]); printf("\n");}
    for(int row=0;row<16;row++){
        set_in(&r1,x+row*2048,0); rknn_run(r1.ctx,NULL);
        for(int o=0;o<4;o++){
            decode(&r1,o,a1[o]);
            float *p=a16[o]+row*n[o];
            double dot=0,na=0,nb=0;
            for(size_t i=0;i<n[o];i++){dot+=(double)p[i]*a1[o][i];na+=(double)p[i]*p[i];nb+=(double)a1[o][i]*a1[o][i];}
            if(row==0||row==1||row==15)
                printf("ROW%02d out%d cos=%+.6f norm16=%9.4f norm1=%9.4f\n",row,o,
                       dot/(sqrt(na)*sqrt(nb)+1e-30),sqrt(na),sqrt(nb));
        }
    }
    return 0;
}
