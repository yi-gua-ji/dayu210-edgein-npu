// E10.1: resident single-process streaming omni runtime on DAYU210.
// Combines vision RKNN + Thinker M=1 (text + E6 hidden states) + Talker + Codec
// in one process, with all RKNN contexts preloaded/warmed at startup.
//
// TCP protocol (default port 18890):
//   VISION <nbytes>\n<[256,1536] FP32>   -> VTIME <ms>\n
//   ASK <ntok> <id0> ... <idN-1> <max_new>\n
//       token id >= 0 : Thinker vocab id
//       token id < 0  : visual token (-1 - k) from last VISION
//     -> for each generated token:
//          TOKEN <id> <thinker_ms> <talker_ms>\n
//          AUDIO <nbytes>\n<1920 float32 PCM>\n
//        DONE <total_ms> <first_audio_ms>\n
//   RESET\n -> OK\n
//   BYE\n
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include "rknn_api.h"

extern int e5_init(const char *dir, int use_core012);
extern void e5_reset(void);
extern int e5_step(int tok, const float *custom_emb, float *feat6144, int skip_lm);
extern const float *e5_get_embed(int tok);
extern int e5_load_state(const char *dir);
extern int e4b_init(const char *dir, int core0);
extern double e4b_prefill(const float *x_in, int ntok);
extern int e4b_save_state(const char *dir);
extern int e84_init(const char *dir, const char *codec_path, int core_talker,
                    int core_codec, int codec_frames, int preload);
extern void e84_reset(void);
extern double e84_frame(const float *feat6144, int *codes, float *pcm_out);
extern void e4b_release(void);
extern int e4b_is_ready(void);

static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static int send_all(int fd,const void *b,size_t n){const char *p=(const char*)b;while(n){ssize_t k=send(fd,p,n,0);if(k<=0)return -1;p+=k;n-=k;}return 0;}
static int send_line(int fd,const char *s){return send_all(fd,s,strlen(s));}
/* read one line without blocking on next payload */
static char rbuf[1<<20]; static int rpos=0, rlen=0;
static int recv_all(int fd,void *b,size_t n){
    char *p=(char*)b;
    if(rpos<rlen){size_t k=(size_t)(rlen-rpos);if(k>n)k=n;memcpy(p,rbuf+rpos,k);rpos+=k;p+=k;n-=k;}
    while(n){ssize_t k=recv(fd,p,n,0);if(k<=0)return -1;p+=k;n-=k;}
    return 0;
}
static int getline_fd(int fd, char *out, int cap){
    int n=0;
    for(;;){
        if(rpos>=rlen){rlen=recv(fd,rbuf,sizeof(rbuf),0);rpos=0;if(rlen<=0)return -1;}
        char c=rbuf[rpos++];
        if(c=='\n'){out[n]=0;return n;}
        if(n<cap-1) out[n++]=c;
    }
}

#define VN 256
#define VD 1536
#define VTOK 64
#define EDIM 2048
static rknn_context vctx=0;
static rknn_tensor_mem *vmem_in=0,*vmem_out=0;
static rknn_tensor_attr via,voa;
static float img_vec[VTOK*EDIM];

static int vision_init(const char *path){
    if(rknn_init(&vctx,(void*)path,0,0,NULL)<0){printf("vision init FAIL\n");return 1;}
    rknn_set_core_mask(vctx,RKNN_NPU_CORE_0_1_2);
    memset(&via,0,sizeof(via)); via.index=0;
    rknn_query(vctx,RKNN_QUERY_INPUT_ATTR,&via,sizeof(via));
    memset(&voa,0,sizeof(voa)); voa.index=0;
    rknn_query(vctx,RKNN_QUERY_OUTPUT_ATTR,&voa,sizeof(voa));
    printf("vision [%u,%u] -> [%u,%u]\n",via.dims[0],via.dims[1],voa.dims[0],voa.dims[1]);
    vmem_in=rknn_create_mem(vctx,VN*VD*4);
    vmem_out=rknn_create_mem(vctx,VTOK*EDIM*4);
    via.type=RKNN_TENSOR_FLOAT32; voa.type=RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(vctx,vmem_in,&via); rknn_set_io_mem(vctx,vmem_out,&voa);
    return 0;
}

static double vision_run(const float *pixels){
    memcpy(vmem_in->virt_addr,pixels,VN*VD*4);
    double t0=now_ms(); rknn_run(vctx,NULL); double ms=now_ms()-t0;
    memcpy(img_vec,vmem_out->virt_addr,VTOK*EDIM*4);
    return ms;
}

int main(int argc,char**argv){
    if(argc<7){
        printf("usage: %s <vision.rknn> <e5-decode-m1> <e4b-runtime> <e84_talker_dir> <codec_f1.rknn> <port>\n",argv[0]);
        return 1;
    }
    const char *vision_p=argv[1], *thinker_dir=argv[2], *pf_dir=argv[3],
               *talker_dir=argv[4], *codec_p=argv[5];
    int port=atoi(argv[6]);
    int core012 = getenv("E10_CORE012") ? atoi(getenv("E10_CORE012")) : 1;
    int codec_core = getenv("E810_CODEC_CORE") ? atoi(getenv("E810_CODEC_CORE")) : 1;
    int t_core = getenv("E810_CORE") ? atoi(getenv("E810_CORE")) : 0;
    double t0=now_ms();
    if(vision_init(vision_p))return 1;
    if(e5_init(thinker_dir,core012))return 1;
    int m64 = getenv("E10_M64") != NULL;
    if(m64 && e4b_init(pf_dir,core012))return 1;
    if(e84_init(talker_dir,codec_p,t_core,codec_core,1,!m64))return 1;
    printf("E10 M64_PREFILL=%d\n",m64); fflush(stdout);
    /* warm up vision once with zeros so first real frame has no lazy init */
    static float zero_px[VN*VD];
    double vt=vision_run(zero_px);
    printf("E10 READY init_ms=%.1f vision_warm_ms=%.1f\n",now_ms()-t0,vt);fflush(stdout);

    int srv=socket(AF_INET,SOCK_STREAM,0); int one=1;
    setsockopt(srv,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    struct sockaddr_in sa; memset(&sa,0,sizeof(sa));
    sa.sin_family=AF_INET; sa.sin_addr.s_addr=htonl(INADDR_ANY); sa.sin_port=htons(port);
    if(bind(srv,(struct sockaddr*)&sa,sizeof(sa))<0 || listen(srv,4)<0){printf("listen FAIL\n");return 1;}

    for(;;){
        int fd=accept(srv,NULL,NULL); if(fd<0)continue;
        printf("E10 CONN\n");fflush(stdout);
        rpos=rlen=0;
        for(;;){
            char cmd[8192];
            int cl=getline_fd(fd,cmd,sizeof(cmd));
            if(cl<0)break;
            if(!strncmp(cmd,"BYE",3)){send_line(fd,"OK\n");break;}
            if(!strncmp(cmd,"RESET",5)){e5_reset();e84_reset();send_line(fd,"OK\n");continue;}
            if(!strncmp(cmd,"VISION ",7)){
                int nb=atoi(cmd+7);
                if(nb!=VN*VD*4){send_line(fd,"ERR bad vision bytes\n");continue;}
                float px[VN*VD];
                if(recv_all(fd,px,nb)<0)break;
                double ms=vision_run(px);
                char rep[64]; snprintf(rep,sizeof(rep),"VTIME %.1f\n",ms); send_line(fd,rep);
                continue;
            }
            if(!strncmp(cmd,"ASK ",4)){
                /* ASK <ntok> <max_new> <id0> ... <idN-1> */
                int ntok=0,max_new=0,n=0;
                char *p=cmd+4;
                sscanf(p,"%d %d %n",&ntok,&max_new,&n); p+=n;
                if(ntok<1||ntok>256||max_new<0||max_new>256){send_line(fd,"ERR bad args\n");continue;}
                int ids[256];
                for(int i=0;i<ntok;i++){
                    char *end=NULL; long v=strtol(p,&end,10);
                    if(end==p){send_line(fd,"ERR bad ids\n");break;}
                    ids[i]=(int)v; p=end;
                }
                double t_start=now_ms(), first_audio=-1;
                int cur=-1, bad=0;
                float feat[3*2048], pcm[1920]; int codes[16];
                /* M=64 batched prefill for first ntok-1 tokens (visual + text) */
                static float xin[256*2048];
                for(int i=0;i<ntok-1;i++){
                    int id=ids[i];
                    if(id<0){
                        int k=-1-id;
                        if(k<0||k>=VTOK){send_line(fd,"ERR bad visual id\n");bad=1;break;}
                        memcpy(xin+(size_t)i*2048,img_vec+(size_t)k*EDIM,2048*sizeof(float));
                    }else memcpy(xin+(size_t)i*2048,e5_get_embed(id),2048*sizeof(float));
                }
                if(bad)continue;
                int npre=ntok-1, n64=getenv("E10_M64")?(npre/64)*64:0;
                double pf=0;
                if(n64>0 && getenv("E10_M64")){
                    pf=e4b_prefill(xin,n64);
                    e4b_save_state("/data/local/tmp/rkllm-npu/e10_state");
                    if(e5_load_state("/data/local/tmp/rkllm-npu/e10_state")){
                        send_line(fd,"ERR state load\n");continue;
                    }
                    e4b_release();
                }else e5_reset();
                char prep[96]; snprintf(prep,sizeof(prep),"PREFILL %.1f ms (M=64:%d tok + M=1:%d tok)\n",pf,n64,npre-n64);
                send_line(fd,prep);
                for(int i=n64;i<npre;i++){
                    int id=ids[i]; const float *ce=NULL;
                    if(id<0) ce=img_vec+(size_t)(-1-id)*EDIM;
                    e5_step(id,ce,NULL,1);
                }
                cur=-1;
                /* generation: token-level streaming E6 -> Talker -> Codec -> PCM */
                int feed=ids[ntok-1];
                for(int s=0;s<max_new && feed>=0;s++){
                    double ts=now_ms();
                    cur=e5_step(feed,NULL,feat,0);
                    double tm=now_ms()-ts;
                    char rep[96]; snprintf(rep,sizeof(rep),"TOKEN %d %.1f\n",cur,tm); send_line(fd,rep);
                    double tt=e84_frame(feat,codes,pcm);
                    send_line(fd,"AUDIO 7680\n"); send_all(fd,pcm,7680);
                    char rep2[64]; snprintf(rep2,sizeof(rep2),"FRAME %.1f\n",tt); send_line(fd,rep2);
                    if(first_audio<0) first_audio=now_ms()-t_start;
                    feed=cur;
                }
                char rep[96]; snprintf(rep,sizeof(rep),"DONE %.1f %.1f\n",now_ms()-t_start,first_audio);
                send_line(fd,rep);
                break;
            }
            send_line(fd,"ERR unknown\n");
        }
        close(fd);
    }
    return 0;
}
