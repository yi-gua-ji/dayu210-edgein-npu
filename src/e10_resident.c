// E11.2 unified resident streaming runtime on DAYU210.
// Uses ONE M=16 Thinker subgraph set for both batched prefill and active=1 decode,
// eliminating the M=64/M=1 state handoff drift. Talker/Codec stream PCM per token.
//
// TCP protocol (default port 18890):
//   ASK <ntok> <max_new> <id0> ... <idN-1>\n -> TOKEN/AUDIO per token, then DONE
//   RESET\n -> OK\n ; BYE\n
// Env:
//   E11_STATE_FILE=<dir>  load prefill state from stage A+B at startup
//   E11_SKIP_PREFILL=1    skip prefill (use loaded state)
//   E810_CORE / E810_CODEC_CORE : physical NPU cores for Talker / Codec
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include "rknn_api.h"

extern int e4b_init(const char *dir, int core0);
extern double e4b_prefill(const float *x_in, int ntok);
extern int e4b_load_state(const char *dir);
extern int e4b_step_one(const float *x, float *out_hidden, int *out_tok);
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
    printf("E11 MEM %-18s avail=%ldMB rss=%ldMB\n",tag,av/1024,rss/1024); fflush(stdout);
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
static float half2f(unsigned short h){
    unsigned int x=(unsigned int)h<<16;
    unsigned int s=x&0x80000000u,e=(x>>23)&0xffu,m=x&0x7fffffu;
    if(e==0) return 0.0f;
    if(e==255) return m?0.0f:(s?-1e30f:1e30f);
    float v=ldexpf((float)(m|0x800000u),(int)e-150);
    return s?-v:v;
}
static unsigned short *g_embed=NULL;
static const float *get_embed(int tok){
    static float e[2048];
    const unsigned short *p=g_embed+(size_t)tok*2048;
    for(int d=0;d<2048;d++) e[d]=half2f(p[d]);
    return e;
}

int main(int argc,char**argv){
    if(argc<6){
        printf("usage: %s <embed_fp16.bin> <e4b-runtime-m16> <e84_talker_dir> <codec_f1.rknn> <port>\n",argv[0]);
        return 1;
    }
    const char *embed_p=argv[1], *m16_dir=argv[2], *talker_dir=argv[3], *codec_p=argv[4];
    int port=atoi(argv[5]);
    int codec_core=getenv("E810_CODEC_CORE")?atoi(getenv("E810_CODEC_CORE")):2;
    int t_core=getenv("E810_CORE")?atoi(getenv("E810_CORE")):1;
    double t0=now_ms();
    int efd=open(embed_p,O_RDONLY); if(efd<0){printf("embed FAIL\n");return 1;}
    g_embed=(unsigned short*)mmap(NULL,(size_t)248320*2048*2,PROT_READ,MAP_PRIVATE,efd,0);
    if(g_embed==MAP_FAILED){printf("embed mmap FAIL\n");return 1;} close(efd);
    if(e4b_init(m16_dir,1)){printf("E11 M16 INIT FAIL\n");return 1;}
    const char *sf=getenv("E11_STATE_FILE");
    if(sf && e4b_load_state(sf)){printf("E11 STATE LOAD FAIL\n");return 1;}
    if(e84_init(talker_dir,codec_p,t_core,codec_core,1,1)){printf("E11 TALKER INIT FAIL\n");return 1;}
    printf("E11 UNIFIED READY init_ms=%.1f core_m16=0 core_talker=%d core_codec=%d\n",
           now_ms()-t0,t_core,codec_core); fflush(stdout);
    mem_snap("READY");

    int srv=socket(AF_INET,SOCK_STREAM,0); int one=1;
    setsockopt(srv,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
    struct sockaddr_in sa; memset(&sa,0,sizeof(sa));
    sa.sin_family=AF_INET; sa.sin_addr.s_addr=htonl(INADDR_ANY); sa.sin_port=htons(port);
    if(bind(srv,(struct sockaddr*)&sa,sizeof(sa))<0 || listen(srv,4)<0){printf("listen FAIL\n");return 1;}

    for(;;){
        int fd=accept(srv,NULL,NULL); if(fd<0)continue;
        printf("E11 CONN\n");fflush(stdout);
        rpos=rlen=0;
        for(;;){
            char cmd[16384];
            int cl=getline_fd(fd,cmd,sizeof(cmd));
            if(cl<0)break;
            if(!strncmp(cmd,"BYE",3)){send_line(fd,"OK\n");break;}
            if(!strncmp(cmd,"RESET",5)){e84_reset();send_line(fd,"OK\n");continue;}
            if(!strncmp(cmd,"ASK ",4)){
                int ntok=0,max_new=0,n=0; char *p=cmd+4;
                sscanf(p,"%d %d %n",&ntok,&max_new,&n); p+=n;
                if(ntok<1||ntok>256||max_new<0||max_new>256){send_line(fd,"ERR bad args\n");continue;}
                int ids[256];
                for(int i=0;i<ntok;i++){char *end=NULL;long v=strtol(p,&end,10);
                    if(end==p){send_line(fd,"ERR bad ids\n");break;}ids[i]=(int)v;p=end;}
                double t_start=now_ms(), first_audio=-1, t_pf=0,t_gen=0,t_talk=0;
                float feat[3*2048], pcm[1920]; int codes[16], cur=-1;
                int skip_pf=(getenv("E11_SKIP_PREFILL")!=NULL);
                if(!skip_pf){
                    static float xin[256*2048];
                    for(int i=0;i<ntok-1;i++) memcpy(xin+(size_t)i*2048,get_embed(ids[i]),2048*sizeof(float));
                    double a=now_ms(); t_pf=e4b_prefill(xin,ntok-1);
                    char rep[80]; snprintf(rep,sizeof(rep),"PREFILL %.1f ms\n",t_pf); send_line(fd,rep);
                }
                int feed=ids[ntok-1];
                for(int s=0;s<max_new && feed>=0;s++){
                    double ts=now_ms();
                    cur=e4b_step_one(get_embed(feed),feat,NULL);
                    double tm=now_ms()-ts; t_gen+=tm;
                    char rep[96]; snprintf(rep,sizeof(rep),"TOKEN %d %.1f\n",cur,tm); send_line(fd,rep);
                    double tt=e84_frame(feat,codes,pcm); t_talk+=tt;
                    send_line(fd,"AUDIO 7680\n"); send_all(fd,pcm,7680);
                    char rep2[64]; snprintf(rep2,sizeof(rep2),"FRAME %.1f\n",tt); send_line(fd,rep2);
                    if(first_audio<0) first_audio=now_ms()-t_start;
                    feed=cur;
                }
                char rep[160]; snprintf(rep,sizeof(rep),"DONE %.1f %.1f gen=%.1f talker_codec=%.1f\n",
                                        now_ms()-t_start,first_audio,t_gen,t_talk);
                send_line(fd,rep);
                break;
            }
            if(!strncmp(cmd,"VISION ",7)){int nb=atoi(cmd+7); char tmp[1<<20];
                if(nb<=(int)sizeof(tmp)){recv_all(fd,tmp,nb);} send_line(fd,"ERR vision disabled in unified mode\n");continue;}
            send_line(fd,"ERR unknown\n");
        }
        close(fd);
    }
    return 0;
}
