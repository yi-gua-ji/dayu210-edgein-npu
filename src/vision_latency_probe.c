// Vision tower RKNN latency probe: <vision.rknn> <pixels.bin> [iters] [core]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static int cmp(const void *a,const void *b){return (int)((*(const double*)a > *(const double*)b) - (*(const double*)b > *(const double*)a));}
int main(int argc,char**argv){
    if(argc<3) return 1;
    int iters=argc>3?atoi(argv[3]):20, core=argc>4?atoi(argv[4]):0;
    rknn_context ctx=0;
    if(rknn_init(&ctx,(void*)argv[1],0,0,NULL)<0){printf("init FAIL\n");return 1;}
    rknn_core_mask cm[3]={RKNN_NPU_CORE_0,RKNN_NPU_CORE_1,RKNN_NPU_CORE_2};
    rknn_set_core_mask(ctx,cm[core%3]);
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(ctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia));
    rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa));
    size_t ie=1,oe=1;
    for(uint32_t i=0;i<ia.n_dims;i++){printf("IN dim%u=%u",i,ia.dims[i]);ie*=ia.dims[i];}
    printf(" type=%d size=%u\n",ia.type,ia.size_with_stride);
    for(uint32_t i=0;i<oa.n_dims;i++){printf("OUT dim%u=%u",i,oa.dims[i]);oe*=oa.dims[i];}
    printf(" type=%d size=%u\n",oa.type,oa.size_with_stride);
    size_t isz=ia.size_with_stride?ia.size_with_stride:ie*2;
    size_t osz=oa.size_with_stride?oa.size_with_stride:oe*2;
    rknn_tensor_mem *im=rknn_create_mem(ctx,isz), *om=rknn_create_mem(ctx,osz);
    rknn_set_io_mem(ctx,im,&ia); rknn_set_io_mem(ctx,om,&oa);
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("open FAIL\n");return 1;}
    if(fread(im->virt_addr,1,isz,f)!=isz){printf("short input\n");return 1;}
    fclose(f);
    double *ts=(double*)malloc(iters*sizeof(double));
    for(int i=0;i<iters;i++){
        double t0=now_ms(); int r=rknn_run(ctx,NULL); double t1=now_ms();
        if(r!=0){printf("RUN-FAIL it=%d ret=%d\n",i,r);return 2;}
        ts[i]=t1-t0;
    }
    qsort(ts,iters,sizeof(double),cmp);
    printf("VISION-PROBE core=%d iters=%d median_ms=%.2f min_ms=%.2f max_ms=%.2f\n",
           core,iters,ts[iters/2],ts[0],ts[iters-1]);
    rknn_destroy(ctx); free(ts);
    return 0;
}
