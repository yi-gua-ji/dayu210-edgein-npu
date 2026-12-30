/* E11.2 stage A+B combined: vision encode || M=16 Thinker load, then batched prefill.
 * Overlaps CPU/NPU vision encoding with 1.95s M16 RKNN context loading so first-audio
 * latency stays within the 3-5s target. Process exit frees all RKNN contexts.
 * usage: e112_stage_ab <vision.rknn> <pixels_f32.bin> <e4b-m16-dir> <embed_fp16.bin> <ids.bin> <state_dir>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include "rknn_api.h"

extern int e4b_init(const char *dir, int core0);
extern double e4b_prefill(const float *x_in, int ntok);
extern int e4b_save_state(const char *dir);

static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static float half2f(unsigned short h){
    unsigned int x=(unsigned int)h<<16;
    unsigned int s=x&0x80000000u,e=(x>>23)&0xffu,m=x&0x7fffffu;
    if(e==0) return 0.0f;
    if(e==255) return m?0.0f:(s?-1e30f:1e30f);
    float v=ldexpf((float)(m|0x800000u), (int)e-150);
    return s?-v:v;
}
typedef struct { const char *dir; int ret; } LoadArg;
static void *load_m16(void *p){ LoadArg *a=(LoadArg*)p; a->ret=e4b_init(a->dir,0); return NULL; }

int main(int argc,char**argv){
    if(argc<7){printf("usage: %s <vision.rknn> <pixels.bin> <e4b-m16> <embed_fp16> <ids.bin> <state_dir>\n",argv[0]);return 1;}
    double t0=now_ms();
    LoadArg la={argv[3],1}; pthread_t th;
    pthread_create(&th,NULL,load_m16,&la);

    rknn_context vctx=0;
    if(rknn_init(&vctx,(void*)argv[1],0,0,NULL)<0){printf("A_INIT FAIL\n");return 1;}
    rknn_set_core_mask(vctx,RKNN_NPU_CORE_0);
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(vctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia));
    rknn_query(vctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa));
    rknn_tensor_mem *im=rknn_create_mem(vctx,256*1536*4);
    rknn_tensor_mem *om=rknn_create_mem(vctx,64*2048*4);
    ia.type=RKNN_TENSOR_FLOAT32; oa.type=RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(vctx,im,&ia); rknn_set_io_mem(vctx,om,&oa);
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("pixels FAIL\n");return 1;}
    if(fread(im->virt_addr,4,256*1536,f)!=256*1536){printf("pixels short\n");return 1;}
    fclose(f);
    double t1=now_ms();
    if(rknn_run(vctx,NULL)<0){printf("A_RUN FAIL\n");return 1;}
    rknn_mem_sync(vctx,om,RKNN_MEMORY_SYNC_FROM_DEVICE);
    float *img=(float*)malloc(64*2048*4);
    memcpy(img,om->virt_addr,64*2048*4);
    double t2=now_ms();
    printf("AB_VISION load=%.1f run=%.1f ms\n",t1-t0,t2-t1);fflush(stdout);

    pthread_join(th,NULL);
    if(la.ret){printf("AB_M16_INIT FAIL\n");return 1;}
    double t3=now_ms();

    f=fopen(argv[5],"rb"); if(!f){printf("ids FAIL\n");return 1;}
    fseek(f,0,SEEK_END); int n=(int)(ftell(f)/4); fseek(f,0,SEEK_SET);
    int32_t *ids=(int32_t*)malloc((size_t)n*4);
    if(fread(ids,4,n,f)!=(size_t)n){printf("ids short\n");return 1;} fclose(f);
    int efd=open(argv[4],O_RDONLY); if(efd<0){printf("embed FAIL\n");return 1;}
    unsigned short *embed=(unsigned short*)mmap(NULL,(size_t)248320*2048*2,PROT_READ,MAP_PRIVATE,efd,0);
    if(embed==MAP_FAILED){printf("embed mmap FAIL\n");return 1;} close(efd);
    int npre=getenv("E112_NPREFILL")?atoi(getenv("E112_NPREFILL")):(n-1);
    float *xin=(float*)malloc((size_t)npre*2048*4);
    for(int i=0;i<npre;i++){
        if(ids[i]<0){int k=-1-ids[i]; if(k<0||k>=64){printf("bad visual id\n");return 1;}
            memcpy(xin+(size_t)i*2048,img+(size_t)k*2048,2048*4);
        }else{
            const unsigned short *e=embed+(size_t)ids[i]*2048;
            for(int d=0;d<2048;d++) xin[(size_t)i*2048+d]=half2f(e[d]);
        }
    }
    double t4=now_ms();
    double ms=e4b_prefill(xin,npre);
    double t5=now_ms();
    if(e4b_save_state(argv[6])){printf("AB_SAVE FAIL\n");return 1;}
    printf("AB_M16 overlap_load=%.1f prep=%.1f run=%.1f ms npre=%d AB_TOTAL=%.1f ms\n",
           t3-t0,t4-t3,ms,npre,now_ms()-t0);fflush(stdout);
    return 0;
}
