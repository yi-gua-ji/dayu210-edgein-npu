/* E11.2: pure M=1 Thinker prefill -> saved state, for M16 vs M1 state comparison. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
extern int e5_init(const char *dir, int use_core012);
extern void e5_reset(void);
extern int e5_step(int tok, const float *custom_emb, float *feat6144, int skip_lm);
extern int e5_save_state(const char *dir);
extern const float *e5_get_embed(int tok);
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
int main(int argc,char**argv){
    if(argc<5){printf("usage: %s <e5-decode-m1> <ids.bin> <img_vec.bin> <out_state_dir>\n",argv[0]);return 1;}
    double t0=now_ms();
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("ids FAIL\n");return 1;}
    fseek(f,0,SEEK_END); int n=(int)(ftell(f)/4); fseek(f,0,SEEK_SET);
    int32_t *ids=(int32_t*)malloc((size_t)n*4);
    if(fread(ids,4,n,f)!=(size_t)n){printf("ids short\n");return 1;} fclose(f);
    float *img=(float*)malloc(64*2048*4);
    f=fopen(argv[3],"rb"); if(!f||fread(img,4,64*2048,f)!=64*2048){printf("img FAIL\n");return 1;} fclose(f);
    if(e5_init(argv[1],0)){printf("e5_init FAIL\n");return 1;}
    e5_reset();
    double t1=now_ms();
    int npre=getenv("E112_NPREFILL")?atoi(getenv("E112_NPREFILL")):(n-1);
    for(int i=0;i<npre;i++){
        int id=ids[i]; const float *ce=(id<0)?img+(size_t)(-1-id)*2048:NULL;
        e5_step(id,ce,NULL,1);
    }
    double t2=now_ms();
    if(e5_save_state(argv[4])){printf("save FAIL\n");return 1;}
    printf("M1_PREFILL init=%.1f run=%.1f ms npre=%d\n",t1-t0,t2-t1,npre);fflush(stdout);
    return 0;
}
