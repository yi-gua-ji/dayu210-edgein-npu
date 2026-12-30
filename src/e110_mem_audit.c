/* E11.0: RKNN memory audit on DAYU210.
 * usage: e110_mem_audit <mode> [args]
 *   stat <file1> <file2> ...   : query RKNN_QUERY_MEM_SIZE per model, no hold
 *   hold <dir> <max_contexts>  : hold contexts until failure, print cumulative
 *   staged <vision.rknn> <m64_dir> <m1_dir> <talker_dir> <codec.rknn>
 *                             : simulate staged A/B/C load+release and print mem curve
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <unistd.h>
#include "rknn_api.h"

static long mem_avail_kb(void){
    FILE *f=fopen("/proc/meminfo","rb"); if(!f)return -1;
    char l[256]; long v=-1;
    while(fgets(l,sizeof(l),f)) if(!strncmp(l,"MemAvailable:",13)){sscanf(l+13,"%ld",&v);break;}
    fclose(f); return v;
}
static long rss_kb(void){
    FILE *f=fopen("/proc/self/status","rb"); if(!f)return -1;
    char l[256]; long v=-1;
    while(fgets(l,sizeof(l),f)) if(!strncmp(l,"VmRSS:",6)){sscanf(l+6,"%ld",&v);break;}
    fclose(f); return v;
}
static void snap(const char *tag){
    printf("MEM %-24s avail=%ld MB rss=%ld MB\n",tag,mem_avail_kb()/1024,rss_kb()/1024);
    fflush(stdout);
}
static int query_one(const char *path, unsigned long *w, unsigned long *i, unsigned long *d){
    rknn_context ctx=0;
    if(rknn_init(&ctx,(void*)path,0,0,NULL)<0) return -1;
    rknn_mem_size ms; memset(&ms,0,sizeof(ms));
    int ret=rknn_query(ctx,RKNN_QUERY_MEM_SIZE,&ms,sizeof(ms));
    if(ret==0){*w+=ms.total_weight_size;*i+=ms.total_internal_size;*d+=ms.total_dma_allocated_size;}
    rknn_destroy(ctx);
    return ret;
}
static int load_dir(const char *dir, const char *suffix, rknn_context **out, int max_n,
                    unsigned long *w, unsigned long *i, unsigned long *d){
    DIR *dp=opendir(dir); if(!dp){printf("opendir FAIL %s\n",dir);return -1;}
    struct dirent *de; int n=0;
    *out=(rknn_context*)calloc((size_t)max_n,sizeof(rknn_context));
    while((de=readdir(dp)) && n<max_n){
        size_t l=strlen(de->d_name), s=strlen(suffix);
        if(l<=s || strcmp(de->d_name+l-s,suffix)) continue;
        char p[1024]; snprintf(p,sizeof(p),"%s/%s",dir,de->d_name);
        if(rknn_init(&(*out)[n],(void*)p,0,0,NULL)<0){
            printf("HOLD_FAIL at n=%d file=%s avail=%ld MB rss=%ld MB\n",
                   n,p,mem_avail_kb()/1024,rss_kb()/1024);
            closedir(dp); return n;
        }
        rknn_mem_size ms; memset(&ms,0,sizeof(ms));
        if(rknn_query((*out)[n],RKNN_QUERY_MEM_SIZE,&ms,sizeof(ms))==0){
            *w+=ms.total_weight_size;*i+=ms.total_internal_size;*d+=ms.total_dma_allocated_size;
        }
        n++;
        if(n%24==0) printf("HOLD n=%d weight=%.1fMB internal=%.1fMB dma=%.1fMB avail=%ldMB rss=%ldMB\n",
                           n,*w/1e6,*i/1e6,*d/1e6,mem_avail_kb()/1024,rss_kb()/1024);
    }
    closedir(dp);
    printf("HOLD_DONE n=%d weight=%.1fMB internal=%.1fMB dma=%.1fMB\n",n,*w/1e6,*i/1e6,*d/1e6);
    return n;
}
static void free_all(rknn_context *c,int n){for(int k=0;k<n;k++) if(c[k]) rknn_destroy(c[k]); free(c);}

int main(int argc,char**argv){
    if(argc<3){printf("usage: %s stat|hold|staged ...\n",argv[0]);return 1;}
    snap("START");
    if(!strcmp(argv[1],"stat")){
        unsigned long w=0,i=0,d=0;
        for(int k=2;k<argc;k++){
            unsigned long w0=0,i0=0,d0=0;
            if(query_one(argv[k],&w0,&i0,&d0)<0){printf("FAIL %s\n",argv[k]);continue;}
            printf("STAT %-56s w=%7.2fMB i=%7.2fMB dma=%7.2fMB\n",
                   strrchr(argv[k],'/')?strrchr(argv[k],'/')+1:argv[k],w0/1e6,i0/1e6,d0/1e6);
            w+=w0;i+=i0;d+=d0;
        }
        printf("STAT_TOTAL w=%.1fMB i=%.1fMB dma=%.1fMB\n",w/1e6,i/1e6,d/1e6);
        snap("STAT_END");
        return 0;
    }
    if(!strcmp(argv[1],"hold")){
        rknn_context *c=NULL;
        unsigned long w=0,i=0,d=0;
        int n=load_dir(argv[2],".rknn",&c,atoi(argv[3]),&w,&i,&d);
        snap("HOLD_END");
        free_all(c,n); snap("AFTER_FREE");
        return 0;
    }
    if(!strcmp(argv[1],"staged") && argc>=7){
        rknn_context vc=0;
        if(rknn_init(&vc,(void*)argv[2],0,0,NULL)<0){printf("vision FAIL\n");return 1;}
        snap("A_VISION_LOADED");
        rknn_destroy(vc); snap("A_VISION_FREED");

        rknn_context *c=NULL; unsigned long w=0,i=0,d=0;
        int n=load_dir(argv[3],".rknn",&c,256,&w,&i,&d);
        snap("B_M64_LOADED");
        free_all(c,n); snap("B_M64_FREED");

        n=load_dir(argv[4],".rknn",&c,256,&w,&i,&d);
        snap("C_M1_LOADED");
        n+=load_dir(argv[5],".rknn",&c,256,&w,&i,&d);
        snap("C_M1_TALKER_LOADED");
        rknn_context cc=0;
        if(rknn_init(&cc,(void*)argv[6],0,0,NULL)<0) printf("codec FAIL\n");
        else snap("C_ALL_LOADED");
        return 0;
    }
    return 1;
}
