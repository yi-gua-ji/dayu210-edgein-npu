/* E11.1 stage A: one-shot vision encoder (process exit frees all RKNN contexts). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rknn_api.h"
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
int main(int argc,char**argv){
    if(argc<4){printf("usage: %s <vision.rknn> <pixels_256x1536_f32.bin> <out_img_vec.bin>\n",argv[0]);return 1;}
    double t0=now_ms();
    rknn_context ctx=0;
    if(rknn_init(&ctx,(void*)argv[1],0,0,NULL)<0){printf("init FAIL\n");return 1;}
    printf("A_LOAD %.1f ms\n",now_ms()-t0);fflush(stdout);
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(ctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia));
    rknn_query(ctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa));
    rknn_tensor_mem *im=rknn_create_mem(ctx,256*1536*4);
    rknn_tensor_mem *om=rknn_create_mem(ctx,64*2048*4);
    ia.type=RKNN_TENSOR_FLOAT32; oa.type=RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(ctx,im,&ia); rknn_set_io_mem(ctx,om,&oa);
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("pixels FAIL\n");return 1;}
    if(fread(im->virt_addr,4,256*1536,f)!=256*1536){printf("pixels short\n");return 1;}
    fclose(f);
    double t1=now_ms();
    if(rknn_run(ctx,NULL)<0){printf("run FAIL\n");return 1;}
    rknn_mem_sync(ctx,om,RKNN_MEMORY_SYNC_FROM_DEVICE);
    double t2=now_ms();
    f=fopen(argv[3],"wb"); fwrite(om->virt_addr,4,64*2048,f); fclose(f);
    printf("A_RUN %.1f ms TOTAL %.1f ms\n",t2-t1,now_ms()-t0);fflush(stdout);
    return 0;
}
