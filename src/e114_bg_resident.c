// E11.4: background-prefill full-duplex resident runtime on DAYU210.
// Uses the verified M=1 Thinker (zero state handoff drift) with persistent state:
//   background loop: VISION -> PREFILL (visual + system context, ~30s, before user speaks)
//   on user question: ASK incremental question tokens -> token-level text + PCM (~2.6s first audio)
//
// TCP protocol (port 18890):
//   VISION <nbytes>\n<[256,1536] FP32>       -> VTIME <ms>\n
//   PREFILL <ntok> <id0> ... <idN-1>\n        -> PREFILL <ms> pos=<pos>\n
//   ASK <ntok> <max_new> <id0> ... <idN-1>\n  -> TOKEN/AUDIO per token, DONE ...\n
//   RESET\n -> OK\n ; BYE\n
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
extern int e84_init(const char *dir, const char *codec_path, int core_talker,
                    int core_codec, int codec_frames, int preload);
extern void e84_reset(void);
extern double e84_frame(const float *feat6144, int *codes, float *pcm_out);

static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static void mem_snap(const char *tag){
    long av=-1,rss=-1; FILE *f=fopen("/proc/meminfo","rb"); char l[256];
    if(f){while(fgets(l,sizeof(l),f))if(!strncmp(l,"MemAvailable:",13)){sscanf(l+13,"%ld",&av);break;}fclose(f);}
    f=fopen("/proc/self/status","rb");
    if(f){while(fgets(l,sizeof(l),f))if(!strncmp(l,"VmRSS:",6)){sscanf(l+6,"%ld",&rss);break;}fclose(f);}
    printf("E11 MEM %-16s avail=%ldMB rss=%ldMB\n",tag,av/1024,rss/1024); fflush(stdout);
}
static int send_all(int fd,const void *b,size_t n){const char *p=(const char*)b;while(n){ssize_t k=send(fd,p,n,0);if(k<=0)return -1;p+=k;n-=k;}return 0;}
static int send_line(int fd,const char *s){return send_all(fd,s,strlen(s));}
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
    if(rknn_init(&vctx,(void*)path,0,0,NULL)<0)return 1;
    rknn_set_core_mask(vctx,RKNN_NPU_CORE_0);
    memset(&via,0,sizeof(via)); via.index=0;
    rknn_query(vctx,RKNN_QUERY_INPUT_ATTR,&via,sizeof(via));
    memset(&voa,0,sizeof(voa)); voa.index=0;
    rknn_query(vctx,RKNN_QUERY_OUTPUT_ATTR,&voa,sizeof(voa));
    vmem_in=rknn_create_mem(vctx,VN*VD*4);
    vmem_out=rknn_create_mem(vctx,VTOK*EDIM*4);
    via.type=RKNN_TENSOR_FLOAT32; voa.type=RKNN_TENSOR_FLOAT32;
    rknn_set_io_mem(vctx,vmem_in,&via); rknn_set_io_mem(vctx,vmem_out,&voa);
    return 0;
}
static double vision_run(const float *pixels){
    memcpy(vmem_in->virt_addr,pixels,VN*VD*4);
    double t0=now_ms(); rknn_run(vctx,NULL);
    rknn_mem_sync(vctx,vmem_out,RKNN_MEMORY_SYNC_FROM_DEVICE);
    usleep(100000);
    double ms=now_ms()-t0;
    memcpy(img_vec,vmem_out->virt_addr,VTOK*EDIM*4);
    return ms;
}
static int parse_ids(const char *p,int ids[],int cap){
    int n=0;
    while(n<cap){char *end=NULL;long v=strtol(p,&end,10);
        if(end==p)break; ids[n++]=(int)v; p=end;
        while(*p==' '||*p=='\t')p++;
    }
    return n;
}

int main(int argc,char**argv){
    if(argc<6){
        printf("usage: %s <vision.rknn> <e5-decode-m1> <e84_talker_dir> <codec_f1.rknn> <port>\n",argv[0]);
        return 1;
    }
    const char *vision_p=argv[1], *m1_dir=argv[2], *talker_dir=argv[3], *codec_p=argv[4];
    int port=atoi(argv[5]);
    int core012=getenv("E10_CORE012")?atoi(getenv("E10_CORE012")):0;
    int codec_core=getenv("E810_CODEC_CORE")?atoi(getenv("E810_CODEC_CORE")):2;
    int t_core=getenv("E810_CORE")?atoi(getenv("E810_CORE")):1;
    double t0=now_ms();
    if(vision_init(vision_p)){printf("vision init FAIL\n");return 1;}
    if(e5_init(m1_dir,core012)){printf("e5 init FAIL\n");return 1;}
    if(e84_init(talker_dir,codec_p,t_core,codec_core,1,1)){printf("e84 init FAIL\n");return 1;}
    static float zero_px[VN*VD];
    double vt=vision_run(zero_px);
    e5_reset();
    printf("E11.4 READY init=%.1f vision_warm=%.1f core_m1=%d talker=%d codec=%d\n",
           now_ms()-t0,vt,core012,t_core,codec_core);fflush(stdout);
    mem_snap("READY");

    int srv=socket(AF_INET,SOCK_STREAM,0); int one=1;
    setsockopt(srv,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    struct sockaddr_in sa; memset(&sa,0,sizeof(sa));
    sa.sin_family=AF_INET; sa.sin_addr.s_addr=htonl(INADDR_ANY); sa.sin_port=htons(port);
    if(bind(srv,(struct sockaddr*)&sa,sizeof(sa))<0 || listen(srv,4)<0){printf("listen FAIL\n");return 1;}

    for(;;){
        int fd=accept(srv,NULL,NULL); if(fd<0)continue;
        printf("E11.4 CONN\n");fflush(stdout);
        rpos=rlen=0;
        for(;;){
            char cmd[16384];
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
            if(!strncmp(cmd,"PREFILL ",8)){
                int ntok=0,n=0; char *p=cmd+8;
                sscanf(p,"%d %n",&ntok,&n); p+=n;
                int ids[256]; int got=parse_ids(p,ids,256);
                if(ntok<1||got<ntok){send_line(fd,"ERR bad prefill ids\n");continue;}
                double a=now_ms();
                for(int i=0;i<ntok;i++){
                    int id=ids[i]; const float *ce=(id<0)?img_vec+(size_t)(-1-id)*EDIM:NULL;
                    e5_step(id,ce,NULL,1);
                }
                char rep[96]; snprintf(rep,sizeof(rep),"PREFILL %.1f ms pos=%d\n",now_ms()-a,ntok);
                send_line(fd,rep); fflush(stdout);
                continue;
            }
            if(!strncmp(cmd,"ASK ",4)){
                int ntok=0,max_new=0,n=0; char *p=cmd+4;
                sscanf(p,"%d %d %n",&ntok,&max_new,&n); p+=n;
                int ids[256]; int got=parse_ids(p,ids,256);
                if(ntok<1||ntok>256||got<ntok||max_new<0||max_new>256){send_line(fd,"ERR bad ask\n");continue;}
                double t_start=now_ms(), first_audio=-1, t_inc=0,t_gen=0,t_talk=0;
                double a=now_ms();
                for(int i=0;i<ntok-1;i++) e5_step(ids[i],NULL,NULL,1);
                t_inc=now_ms()-a;
                float feat[3*2048], pcm[1920]; int codes[16], cur=ids[ntok-1];
                for(int s=0;s<max_new && cur>=0;s++){
                    double ts=now_ms();
                    cur=e5_step(cur,NULL,feat,0);
                    double tm=now_ms()-ts; t_gen+=tm;
                    char rep[96]; snprintf(rep,sizeof(rep),"TOKEN %d %.1f\n",cur,tm); send_line(fd,rep);
                    double tt=e84_frame(feat,codes,pcm); t_talk+=tt;
                    send_line(fd,"AUDIO 7680\n"); send_all(fd,pcm,7680);
                    char rep2[64]; snprintf(rep2,sizeof(rep2),"FRAME %.1f\n",tt); send_line(fd,rep2);
                    if(first_audio<0) first_audio=now_ms()-t_start;
                }
                char rep[160]; snprintf(rep,sizeof(rep),"DONE %.1f %.1f inc=%.1f gen=%.1f talker_codec=%.1f\n",
                                        now_ms()-t_start,first_audio,t_inc,t_gen,t_talk);
                send_line(fd,rep); fflush(stdout);
                break;
            }
            send_line(fd,"ERR unknown\n");
        }
        close(fd);
    }
    return 0;
}
