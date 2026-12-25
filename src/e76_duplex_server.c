// E7.6: resident duplex decision server on DAYU210.
// Reuses StateHead (e76_state_head.c) and DecisionHead (e73_decision.h).
// Protocol on TCP 9000:
//   AUDIO <nbytes>\n<400x128 float32 mel> -> STATE <8 floats>\n
//   PLAYBACK_START / PLAYBACK_STOP         -> PLAYBACK <0|1>\n
//   DECIDE                                 -> DECISION <action> <p0>,<p1>,<p2>\n
//   BYE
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
#include "e76_state_head.c"

#define AUDIO_IN (128 * 400)
#define AUDIO_OUT (SV * DHID)
#define MAX_STEPS 64
#define E6_LAYERS 6
#define LAYER_IDX {1, 2, 3}   // [8,10,12] inside {0,8,10,12,16,23}

static float half2f(unsigned short h){
    unsigned int s=(h&0x8000u)<<16,e=(h>>10)&0x1fu,m=h&0x3ffu,o;
    if(e==0){if(!m)o=s;else{float x=ldexpf((float)m,-24);if(s)x=-x;return x;}}
    else if(e==31)o=s|0x7f800000u|(m<<13);
    else o=s|((e+112)<<23)|(m<<13);
    float r;memcpy(&r,&o,4);return r;
}
static unsigned short f2half(float f){
    unsigned int x;memcpy(&x,&f,4);
    unsigned int s=(x>>16)&0x8000u,e=(x>>23)&0xffu,m=x&0x7fffffu;
    if(e==255)return (unsigned short)(s|0x7c00u|(m?0x200u:0));
    int ne=(int)e-127+15;
    if(ne<=0)return (unsigned short)(s|(m>>(14-ne)));
    if(ne>=31)return (unsigned short)(s|0x7c00u);
    return (unsigned short)(s|((unsigned int)ne<<10)|(m>>13));
}

static float qnt_scale(const rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
}
static rknn_context actx = 0;
static rknn_tensor_attr aia, aoa;
static rknn_tensor_mem *aimem = 0, *aomem = 0;
static StateHead sh;
static Dec dec;
static float (*feat_stream)[E6_LAYERS][DHID] = NULL;
static float cand[DT][DL][DHID];     // suffix / last_audio / first_audio x 3 layers
static float g_state[10] = {0};
static int g_playing = 0, g_silence = 0, g_since_play = 0, g_step = 0;
static int seg_active = 0, seg_start = 0, last_spoken = 0;
static const int didx[3] = LAYER_IDX;

static void copy_capture(int capture, int step){
    for(int l=0;l<DL;l++)
        memcpy(cand[capture][l], feat_stream[step][didx[l]], DHID*sizeof(float));
}
static void read_line(FILE *f, char *buf, int n){
    if(!fgets(buf,n,f)) buf[0]=0;
    size_t l=strlen(buf); while(l && (buf[l-1]=='\n'||buf[l-1]=='\r')) buf[--l]=0;
}
static void send_state(FILE *f, const float *pr, float bc, float en){
    fprintf(f,"STATE %.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
            pr[0],pr[1],pr[2],pr[3],pr[4],pr[5],bc,en);
    fflush(f);
}

int main(int argc, char **argv){
    if(argc<6){
        printf("usage: %s <state_audio.rknn> <state_weights> <decision_dir> <e6_feat.bin> [port]\n",argv[0]);
        return 1;
    }
    int port = argc>5 ? atoi(argv[5]) : 9000;
    if(rknn_init(&actx,argv[1],0,0,NULL)<0){printf("rknn_init FAIL\n");return 1;}
    rknn_set_core_mask(actx,RKNN_NPU_CORE_0);
    memset(&aia,0,sizeof(aia)); memset(&aoa,0,sizeof(aoa));
    aia.index=0; aoa.index=0;
    rknn_query(actx,RKNN_QUERY_INPUT_ATTR,&aia,sizeof(aia));
    rknn_query(actx,RKNN_QUERY_OUTPUT_ATTR,&aoa,sizeof(aoa));
    size_t isz=(aia.type==RKNN_TENSOR_FLOAT16)?2:4, osz=(aoa.type==RKNN_TENSOR_FLOAT16)?2:4;
    aimem=rknn_create_mem(actx,AUDIO_IN*isz); aomem=rknn_create_mem(actx,AUDIO_OUT*osz);
    rknn_set_io_mem(actx,aimem,&aia); rknn_set_io_mem(actx,aomem,&aoa);
    if(sh_load(&sh,argv[2])){printf("StateHead load FAIL\n");return 1;}
    if(dec_load(&dec,argv[3])){printf("DecisionHead load FAIL\n");return 1;}
    FILE *ef=fopen(argv[4],"rb"); if(!ef){printf("missing e6_feat.bin\n");return 1;}
    feat_stream=(float(*)[E6_LAYERS][DHID])calloc(MAX_STEPS,sizeof(*feat_stream));
    size_t nstep=fread(feat_stream,sizeof(float),MAX_STEPS*E6_LAYERS*DHID,ef);
    fclose(ef); nstep/=(E6_LAYERS*DHID);
    if(!nstep){printf("empty e6_feat.bin\n");return 1;}
    printf("E76 SERVER READY steps=%zu port=%d in_type=%d out_type=%d\n",nstep,port,aia.type,aoa.type);
    fflush(stdout);

    int srv=socket(AF_INET,SOCK_STREAM,0);
    int opt=1; setsockopt(srv,SOL_SOCKET,SO_REUSEADDR,&opt,sizeof(opt));
    struct sockaddr_in addr; memset(&addr,0,sizeof(addr));
    addr.sin_family=AF_INET; addr.sin_addr.s_addr=htonl(INADDR_ANY); addr.sin_port=htons(port);
    if(bind(srv,(struct sockaddr*)&addr,sizeof(addr))<0 || listen(srv,4)<0){printf("bind/listen FAIL\n");return 1;}
    for(;;){
        int fd=accept(srv,NULL,NULL); if(fd<0) continue;
        FILE *in=fdopen(fd,"rb"), *out=fdopen(dup(fd),"wb");
        char cmd[256];
        while(1){
        read_line(in,cmd,sizeof(cmd));
        if(!cmd[0] || strcmp(cmd,"BYE")==0) break;
        if(strncmp(cmd,"AUDIO ",6)==0){
            int nb=atoi(cmd+6);
            float *mel=(float*)malloc(nb);
            if(nb!=(int)(AUDIO_IN*sizeof(float)) || fread(mel,1,nb,in)!=(size_t)nb){
                fprintf(out,"ERROR bad audio\n");fflush(out);free(mel);continue;
            }
            if(aia.type==RKNN_TENSOR_INT8){
                float sc=qnt_scale(&aia); int zp=(aia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?aia.zp:0;
                signed char *p=(signed char*)aimem->virt_addr;
                for(int i=0;i<AUDIO_IN;i++){
                    float v=mel[i]/sc+zp;
                    p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));
                }
            } else if(isz==2){unsigned short *p=(unsigned short*)aimem->virt_addr;for(int i=0;i<AUDIO_IN;i++)p[i]=f2half(mel[i]);}
            else memcpy(aimem->virt_addr,mel,AUDIO_IN*sizeof(float));
            free(mel);
            rknn_run(actx,NULL);
            float *emb=(float*)malloc(AUDIO_OUT*sizeof(float));
            if(aoa.type==RKNN_TENSOR_INT8){
                float sc=qnt_scale(&aoa); int zp=(aoa.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?aoa.zp:0;
                signed char *p=(signed char*)aomem->virt_addr;
                for(int i=0;i<AUDIO_OUT;i++) emb[i]=(float)(p[i]-zp)*sc;
            } else if(osz==2)for(int i=0;i<AUDIO_OUT;i++)emb[i]=half2f(((unsigned short*)aomem->virt_addr)[i]);
            else memcpy(emb,aomem->virt_addr,AUDIO_OUT*sizeof(float));
            float out8[8],pr[6],mx=-1e30f,sum=0;
            sh_forward(&sh,emb,g_playing,g_since_play,g_silence,out8);
            free(emb);
            for(int i=0;i<6;i++){if(out8[i]>mx)mx=out8[i];}
            for(int i=0;i<6;i++){pr[i]=expf(out8[i]-mx);sum+=pr[i];}
            for(int i=0;i<6;i++){pr[i]/=sum;g_state[i]=pr[i];}
            g_state[6]=1.0f/(1.0f+expf(-out8[6]));
            g_state[7]=1.0f/(1.0f+expf(-out8[7]));
            g_state[8]=4.0f; g_state[9]=3.0f;
            int speaking=(pr[1]+pr[3]+pr[4])>=0.3f;
            int step=g_step%MAX_STEPS;
            if(speaking){seg_active=1;last_spoken=step;}
            else seg_active=0;
            copy_capture(0,step);                       // suffix = current position
            copy_capture(1,last_spoken);                // last_audio = last speaking position
            copy_capture(2,seg_active?seg_start:0);     // first_audio = segment onset
            if(g_since_play<50) g_since_play++;
            if(!speaking) g_silence=(g_silence<80)?g_silence+1:80; else g_silence=0;
            send_state(out,pr,g_state[6],g_state[7]);
        } else if(strncmp(cmd,"HIDDEN ",7)==0){
            int nb=atoi(cmd+7);
            size_t need=(size_t)E6_LAYERS*DHID*sizeof(float);
            if(nb!=(int)need){fprintf(out,"ERROR bad hidden\n");fflush(out);continue;}
            float *buf=(float*)malloc(nb);
            if(fread(buf,1,nb,in)!=(size_t)nb){fprintf(out,"ERROR short hidden\n");fflush(out);free(buf);continue;}
            int slot=g_step%MAX_STEPS;
            memcpy(feat_stream[slot],buf,need);
            free(buf);
            if(!seg_active){seg_active=1;seg_start=slot;}
            last_spoken=slot;
            copy_capture(0,slot);
            copy_capture(1,last_spoken);
            copy_capture(2,seg_active?seg_start:0);
            g_step++;
            fprintf(stderr,"HIDDEN slot=%d g_step=%d\n",slot,g_step);
            fprintf(out,"HIDDEN %d\n",g_step);fflush(out);
        } else if(strcmp(cmd,"PLAYBACK_START")==0){
            g_playing=1;g_since_play=0;
            fprintf(out,"PLAYBACK 1\n");fflush(out);
        } else if(strcmp(cmd,"PLAYBACK_STOP")==0){
            g_playing=0;g_since_play=0;
            fprintf(out,"PLAYBACK 0\n");fflush(out);
        } else if(strcmp(cmd,"DECIDE")==0){
            float pr[3]; dec_run(&dec,(const float*)cand,g_state,g_playing,pr);
            int idx=(pr[0]>=pr[1]&&pr[0]>=pr[2])?0:((pr[1]>=pr[2])?1:2);
            if(!g_playing && idx==0 && pr[0]<0.548f) idx=1;   // minimum_answer
            const char *an[3]={"answer","listen","ignore"};
            fprintf(out,"DECISION %s %.5f,%.5f,%.5f\n",an[idx],pr[0],pr[1],pr[2]);
            fflush(out);
        } else if(strcmp(cmd,"BYE")==0){
            break;
        } else {fprintf(out,"ERROR unknown\n");fflush(out);}
        }
        fclose(in);fclose(out);
    }
    close(srv);
    return 0;
}
