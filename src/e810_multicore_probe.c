// E8.10: probe whether separate RKNN contexts bound to distinct physical NPU cores
// can execute concurrently from pthreads (per-context core binding vs shared core mask).
// Usage: e810_multicore_probe <modelA.rknn> <modelB.rknn> [iters]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "rknn_api.h"
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}

typedef struct {
    const char *path; int core; int iters;
    rknn_context ctx; rknn_tensor_mem *im, *om;
    size_t isz, osz; double ms; int fail;
} Job;

static rknn_core_mask cmask(int c){
    switch(c){case 0:return RKNN_NPU_CORE_0;case 1:return RKNN_NPU_CORE_1;
              case 2:return RKNN_NPU_CORE_2;case 3:return RKNN_NPU_CORE_0_1;
              default:return RKNN_NPU_CORE_0_1_2;}
}
static int job_init(Job *j){
    j->fail=0;
    if(rknn_init(&j->ctx,(void*)j->path,0,0,NULL)<0){j->fail=1;return -1;}
    if(rknn_set_core_mask(j->ctx,cmask(j->core))<0){j->fail=2;return -2;}
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    if(rknn_query(j->ctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia))<0){j->fail=3;return -3;}
    if(rknn_query(j->ctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa))<0){j->fail=4;return -4;}
    size_t ie=1; for(uint32_t i=0;i<ia.n_dims;i++) ie*=ia.dims[i];
    j->isz=ia.size_with_stride?ia.size_with_stride:ie*1;
    size_t oe=1; for(uint32_t i=0;i<oa.n_dims;i++) oe*=oa.dims[i];
    j->osz=oa.size_with_stride?oa.size_with_stride:oe*(oa.type==RKNN_TENSOR_INT8?1:2);
    j->im=rknn_create_mem(j->ctx,j->isz); j->om=rknn_create_mem(j->ctx,j->osz);
    rknn_set_io_mem(j->ctx,j->im,&ia); rknn_set_io_mem(j->ctx,j->om,&oa);
    memset(j->im->virt_addr,0,j->isz);
    return 0;
}
static void *job_run(void *p){
    Job *j=(Job*)p;
    double t0=now_ms();
    for(int i=0;i<j->iters;i++){
        int r=rknn_run(j->ctx,NULL);
        if(r!=0){printf("E810 RUN-FAIL core=%d it=%d ret=%d\n",j->core,i,r);j->fail=5;break;}
    }
    j->ms=now_ms()-t0;
    return NULL;
}
static double run_seq(Job *a, Job *b, int iters){
    a->iters=iters; b->iters=iters;
    job_init(a); job_init(b);
    double t0=now_ms();
    job_run(a); job_run(b);
    double wall=now_ms()-t0;
    printf("E810 SEQ   A(core%d)=%.1fms B(core%d)=%.1fms wall=%.1fms fail=%d/%d\n",
           a->core,a->ms,b->core,b->ms,wall,a->fail,b->fail);
    rknn_destroy(a->ctx); rknn_destroy(b->ctx);
    return wall;
}
static double run_par(Job *a, Job *b, Job *c, int iters){
    a->iters=b->iters=iters; if(c) c->iters=iters;
    int ra=job_init(a), rb=job_init(b), rc=c?job_init(c):0;
    if(ra||rb||rc){printf("E810 PAR INIT FAIL %d/%d/%d\n",ra,rb,rc);return -1;}
    pthread_t ta,tb,tc;
    double t0=now_ms();
    pthread_create(&ta,NULL,job_run,a);
    pthread_create(&tb,NULL,job_run,b);
    if(c) pthread_create(&tc,NULL,job_run,c);
    pthread_join(ta,NULL); pthread_join(tb,NULL); if(c) pthread_join(tc,NULL);
    double wall=now_ms()-t0;
    printf("E810 PAR   A(core%d)=%.1f B(core%d)=%.1f%s wall=%.1fms fail=%d/%d/%d\n",
           a->core,a->ms,b->core,b->ms,c?" +C":"",wall,a->fail,b->fail,c?c->fail:0);
    rknn_destroy(a->ctx); rknn_destroy(b->ctx); if(c) rknn_destroy(c->ctx);
    return wall;
}
int main(int argc,char**argv){
    if(argc<3){printf("usage: %s <A.rknn> <B.rknn> [iters]\n",argv[0]);return 1;}
    int it=argc>3?atoi(argv[3]):300;
    Job a={argv[1],0}, b={argv[2],0}, c={argv[1],0};
    double seq=run_seq(&a,&b,it);
    a.core=0; b.core=1; c.core=2;
    double par2=run_par(&a,&b,NULL,it);
    double par3=run_par(&a,&b,&c,it);
    printf("E810 SPEEDUP 2core=%.2fx 3core=%.2fx (seq=%.1f par2=%.1f par3=%.1f)\n",
           seq/par2,seq/par3,seq,par2,par3);
    return 0;
}
