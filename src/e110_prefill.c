/* E11.1 stage B: one-shot M=64 batched Thinker prefill (process exit frees contexts).
 * usage: e110_prefill <e4b-runtime> <embed_fp16.bin> <ids.bin> <img_vec.bin> <state_dir>
 * ids.bin: int32 array; id>=0 = vocab id, id<0 = visual token (-1-k).
 * Prefills first n-1 tokens (excluding the last prompt token, which M=1 decode feeds).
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
int main(int argc,char**argv){
    if(argc<6){printf("usage: %s <e4b-runtime> <embed_fp16.bin> <ids.bin> <img_vec.bin> <state_dir>\n",argv[0]);return 1;}
    double t0=now_ms();
    FILE *f=fopen(argv[3],"rb"); if(!f){printf("ids FAIL\n");return 1;}
    fseek(f,0,SEEK_END); int n=(int)(ftell(f)/4); fseek(f,0,SEEK_SET);
    int32_t *ids=(int32_t*)malloc((size_t)n*4);
    if(fread(ids,4,n,f)!=(size_t)n){printf("ids short\n");return 1;} fclose(f);
    float *img=(float*)malloc(64*2048*4);
    f=fopen(argv[4],"rb"); if(!f || fread(img,4,64*2048,f)!=64*2048){printf("img FAIL\n");return 1;} fclose(f);
    int efd=open(argv[2],O_RDONLY); if(efd<0){printf("embed FAIL\n");return 1;}
    unsigned short *embed=(unsigned short*)mmap(NULL,(size_t)248320*2048*2,PROT_READ,MAP_PRIVATE,efd,0);
    if(embed==MAP_FAILED){printf("embed mmap FAIL\n");return 1;} close(efd);
    int npre=getenv("E11_NPREFILL")?atoi(getenv("E11_NPREFILL")):(n-1);
    float *xin=(float*)malloc((size_t)npre*2048*4);
    for(int i=0;i<npre;i++){
        if(ids[i]<0){int k=-1-ids[i]; if(k<0||k>=64){printf("bad visual id\n");return 1;}
            memcpy(xin+(size_t)i*2048,img+(size_t)k*2048,2048*4);
        }else{
            const unsigned short *e=embed+(size_t)ids[i]*2048;
            for(int d=0;d<2048;d++) xin[(size_t)i*2048+d]=half2f(e[d]);
        }
    }
    printf("B_PREP %.1f ms npre=%d\n",now_ms()-t0,npre);fflush(stdout);
    if(e4b_init(argv[1],0)){printf("B_INIT FAIL\n");return 1;}
    double t1=now_ms();
    double ms=e4b_prefill(xin,npre);
    double t2=now_ms();
    if(e4b_save_state(argv[5])){printf("B_SAVE FAIL\n");return 1;}
    printf("B_RUN %.1f ms B_LOAD %.1f ms B_TOTAL %.1f ms\n",ms,t1-t0,now_ms()-t0);fflush(stdout);
    return 0;
}
