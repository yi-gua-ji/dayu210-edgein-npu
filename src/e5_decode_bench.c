// E5.2: M=1 decode NPU probe (single-token W8A8 subgraphs)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "rknn_api.h"
#define MAXO 8
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static int cmpd(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static float qnt_scale(const rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
}
static size_t tensor_bytes(const rknn_tensor_attr *a){
    size_t n=1; for(uint32_t i=0;i<a->n_dims;i++) n*=a->dims[i];
    int esz=(a->type==RKNN_TENSOR_INT8||a->type==RKNN_TENSOR_UINT8)?1:(a->type==RKNN_TENSOR_FLOAT16?2:4);
    return n*esz;
}
typedef struct { rknn_context ctx; rknn_tensor_mem *imem,*omem[MAXO]; rknn_tensor_attr ia,oa[MAXO];
                 int n_out; size_t in_bytes; } RK;
static int rk_load(RK *r,const char *path,int core0){
    memset(r,0,sizeof(*r));
    if(rknn_init(&r->ctx,(void*)path,0,0,NULL)<0){printf("init FAIL %s\n",path);return 1;}
    rknn_set_core_mask(r->ctx,core0?RKNN_NPU_CORE_0:RKNN_NPU_CORE_0_1_2);
    memset(&r->ia,0,sizeof(r->ia)); r->ia.index=0;
    rknn_query(r->ctx,RKNN_QUERY_INPUT_ATTR,&r->ia,sizeof(r->ia));
    r->in_bytes=tensor_bytes(&r->ia);
    r->imem=rknn_create_mem(r->ctx,r->in_bytes);
    rknn_set_io_mem(r->ctx,r->imem,&r->ia);
    rknn_input_output_num io; memset(&io,0,sizeof(io));
    rknn_query(r->ctx,RKNN_QUERY_IN_OUT_NUM,&io,sizeof(io));
    r->n_out=io.n_output>MAXO?MAXO:io.n_output;
    for(int i=0;i<r->n_out;i++){
        memset(&r->oa[i],0,sizeof(r->oa[i])); r->oa[i].index=i;
        rknn_query(r->ctx,RKNN_QUERY_OUTPUT_ATTR,&r->oa[i],sizeof(r->oa[i]));
        r->omem[i]=rknn_create_mem(r->ctx,tensor_bytes(&r->oa[i]));
        rknn_set_io_mem(r->ctx,r->omem[i],&r->oa[i]);
    }
    return 0;
}
static int rk_run(RK *r,const float *in){
    float sc=qnt_scale(&r->ia);
    int zp=(r->ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->ia.zp:0;
    signed char *p=(signed char*)r->imem->virt_addr;
    size_t n=r->in_bytes;
    for(size_t i=0;i<n;i++){
        float v=in[i]/sc+zp;
        p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));
    }
    return rknn_run(r->ctx,NULL);
}
static double bench_rk(RK *r,const float *in,int iters){
    double ts[iters];
    for(int k=0;k<iters;k++){
        double t0=now_ms();
        if(rk_run(r,in)!=0){printf("rknn_run FAIL\n");return -1;}
        ts[k]=now_ms()-t0;
    }
    qsort(ts,iters,sizeof(double),cmpd);
    return ts[iters/2];
}
int main(int argc,char **argv){
    if(argc<2){printf("usage: %s <dir> [core0:0|1]\n",argv[0]);return 1;}
    const char *dir=argv[1]; int core0=(argc>2)?atoi(argv[2]):1;
    char p[512];
    float *in_tok=(float*)malloc(2048*sizeof(float));
    snprintf(p,sizeof(p),"%s/in_x.bin",dir);
    FILE *f=fopen(p,"rb"); fread(in_tok,sizeof(float),2048,f); fclose(f);
    printf("M=1 DECODE PROBE core0=%d\n",core0); fflush(stdout);
    const char *tags_lin[]={"L00_qkv","L00_o","L00_mlp_up","L00_mlp_down"};
    const char *tags_full[]={"L03_qkv","L03_o","L03_mlp_up","L03_mlp_down"};
    double sum_lin=0,sum_full=0;
    for(int g=0;g<2;g++){
        const char **tags=g?tags_full:tags_lin;
        double s=0;
        for(int k=0;k<4;k++){
            RK r; snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,tags[k]);
            if(rk_load(&r,p,core0))return 1;
            double ms=bench_rk(&r,in_tok,20);
            signed char *o=(signed char*)r.omem[0]->virt_addr;
            printf("  %-16s median=%.3f ms  out0=%d\n",tags[k],ms,(int)o[0]);
            s+=ms;
            rknn_destroy(r.ctx);
        }
        if(g)sum_full=s; else sum_lin=s;
        printf("  LAYER TOTAL=%.3f ms\n",s); fflush(stdout);
    }
    // LM Head 32 shards (M=1), input = ref_final first token
    snprintf(p,sizeof(p),"%s/ref_final.bin",dir);
    f=fopen(p,"rb"); fread(in_tok,sizeof(float),2048,f); fclose(f);
    RK lm[32]; memset(lm,0,sizeof(lm));
    for(int k=0;k<32;k++){
        snprintf(p,sizeof(p),"%s/lm_head_n32_s%d_w8a8.rknn",dir,k);
        if(rk_load(&lm[k],p,core0))return 1;
    }
    double ts[10];
    for(int it=0;it<10;it++){
        double t0=now_ms();
        for(int k=0;k<32;k++) if(rk_run(&lm[k],in_tok)!=0){printf("lm FAIL %d\n",k);return 2;}
        ts[it]=now_ms()-t0;
    }
    qsort(ts,10,sizeof(double),cmpd);
    printf("  LMHEAD 32 shards median=%.3f ms\n",ts[5]);
    printf("PROBE SUMMARY: linear_layer=%.3f full_layer=%.3f lm_head=%.3f ms\n",
           sum_lin,sum_full,ts[5]);
    printf("E5-DECODE-PROBE-DONE\n"); fflush(stdout);
    return 0;
}
