// E7.6: resident duplex decision server on DAYU210.
// Reuses StateHead (e76_state_head.c) and DecisionHead (e73_decision.h).
// Protocol on TCP 9000:
//   AUDIO <nbytes>\n<400x128 float32 mel> -> STATE <8 floats>\n
//   PLAYBACK_START / PLAYBACK_STOP         -> PLAYBACK <0|1>\n
//   DECIDE                                 -> DECISION <action> <p0>,<p1>,<p2>\n
//   BYE
// E7.7: official StateHead input = 48 audio vectors + 4 prefix embeddings
// through Thinker first 8 layers + final norm, reusing e4b_model.c W8A8 kernels.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#define E4B_NO_MAIN
#include "e4b_model.c"
#include "e76_state_head.c"

#define AUDIO_IN (128 * 400)
#define AUDIO_OUT (SV * DHID)
#define MAX_STEPS 64
#define E6_LAYERS 6
#define LAYER_IDX {1, 2, 3}   // [8,10,12] inside {0,8,10,12,16,23}
#define O8_M 64
#define O8_DEPTH 8
static rknn_context actx = 0;
static rknn_tensor_attr aia, aoa;
static rknn_tensor_mem *aimem = 0, *aomem = 0;
static StateHead sh;
static Dec dec;
static float (*feat_stream)[E6_LAYERS][DHID] = NULL;
static float cand[DT][DL][DHID];     // suffix / last_audio / first_audio x 3 layers
static float g_state[10] = {0};
static int g_playing = 0, g_silence = 0, g_since_play = 0, g_step = 0;
static float g_last_feats[AUDIO_OUT], g_last_emb[AUDIO_OUT];
static int seg_active = 0, seg_start = 0, last_spoken = 0;
static const int didx[3] = LAYER_IDX;

typedef struct {
    Layer L[NL];
    Session S;
    float *w_final, *prefix_emb, *cos_t, *sin_t;
    float *x_in, *h, *x1, *h2, *act, *ao, *ao_g, *x_buf, *x_alt;
} Official8;
static Official8 o8;

static float *load_f32_path(const char *path, size_t n){
    FILE *f=fopen(path,"rb"); if(!f){printf("missing %s\n",path);return NULL;}
    float *a=(float*)malloc(n*sizeof(float));
    if(fread(a,sizeof(float),n,f)!=n){fclose(f);free(a);printf("short %s\n",path);return NULL;}
    fclose(f); return a;
}

static int official8_init(const char *dir, const char *prefix_path){
    setenv("E4B_DEPTH","8",1);
    setenv("E4B_CORE0","1",1);
    if(!getenv("OMP_NUM_THREADS")) omp_set_num_threads(4);
    g_dir = dir; g_core0 = 1; g_mode = 1;
    memset(o8.L,0,sizeof(o8.L));
    float inv_freq[ROT/2];
    for(int i=0;i<ROT/2;i++) inv_freq[i]=1.0f/powf(1e7f,(float)(2*i)/(float)ROT);
    o8.cos_t=(float*)malloc(O8_M*ROT*sizeof(float));
    o8.sin_t=(float*)malloc(O8_M*ROT*sizeof(float));
    for(int t=0;t<O8_M;t++) for(int i=0;i<ROT;i++){
        float f=(float)t*inv_freq[i%(ROT/2)];
        o8.cos_t[t*ROT+i]=cosf(f); o8.sin_t[t*ROT+i]=sinf(f);
    }
    size_t lin_qkv[4]={(size_t)O8_M*16,(size_t)O8_M*16,(size_t)O8_M*QKV,(size_t)O8_M*HID};
    size_t full_qkv[3]={(size_t)O8_M*QDIM,(size_t)O8_M*KVDIM,(size_t)O8_M*KVDIM};
    size_t mu_out[2]={(size_t)O8_M*FFN,(size_t)O8_M*FFN};
    size_t o_out[1]={(size_t)O8_M*HID};
    for(int i=0;i<O8_DEPTH;i++){
        char tag[32]; snprintf(tag,sizeof(tag),"L%02d_",i);
        o8.L[i].full=(i%4==3);
        char n[64];
        snprintf(n,sizeof(n),"%sw_in_ln",tag); o8.L[i].w_in=load_f32(dir,n,HID);
        snprintf(n,sizeof(n),"%sw_post_ln",tag); o8.L[i].w_post=load_f32(dir,n,HID);
        if(o8.L[i].full){
            snprintf(n,sizeof(n),"%sw_q_norm",tag); o8.L[i].w_qnorm=load_f32(dir,n,HD);
            snprintf(n,sizeof(n),"%sw_k_norm",tag); o8.L[i].w_knorm=load_f32(dir,n,HD);
        } else {
            snprintf(n,sizeof(n),"%sw_gdn_norm",tag); o8.L[i].w_gdn_norm=load_f32(dir,n,D);
            snprintf(n,sizeof(n),"%sw_A_log",tag); o8.L[i].w_Alog=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"%sw_dt_bias",tag); o8.L[i].w_dtb=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"%sw_conv1d",tag); o8.L[i].w_conv=load_f32(dir,n,QKV*4);
        }
        snprintf(n,sizeof(n),"%sqkv",tag);
        if(rk_load(&o8.L[i].qkv,RKNN(n),O8_M*HID,
                   o8.L[i].full?full_qkv:lin_qkv,o8.L[i].full?3:4)) return 1;
        snprintf(n,sizeof(n),"%so",tag);
        if(rk_load(&o8.L[i].o,RKNN(n),O8_M*HID,o_out,1)) return 1;
        snprintf(n,sizeof(n),"%smlp_up",tag);
        if(rk_load(&o8.L[i].mu,RKNN(n),O8_M*HID,mu_out,2)) return 1;
        snprintf(n,sizeof(n),"%smlp_down",tag);
        if(rk_load(&o8.L[i].md,RKNN(n),O8_M*FFN,o_out,1)) return 1;
    }
    o8.w_final=load_f32(dir,"w_final_norm",HID);
    o8.prefix_emb=load_f32_path(prefix_path,4*HID);
    if(!o8.w_final || !o8.prefix_emb) return 1;
    session_init(&o8.S);
    o8.x_in=(float*)malloc(O8_M*HID*sizeof(float));
    o8.h=(float*)malloc(O8_M*HID*sizeof(float));
    o8.x1=(float*)malloc(O8_M*HID*sizeof(float));
    o8.h2=(float*)malloc(O8_M*HID*sizeof(float));
    o8.act=(float*)malloc(O8_M*FFN*sizeof(float));
    o8.ao=(float*)malloc(O8_M*HID*sizeof(float));
    o8.ao_g=(float*)malloc(O8_M*HID*sizeof(float));
    o8.x_buf=(float*)malloc(O8_M*HID*sizeof(float));
    o8.x_alt=(float*)malloc(O8_M*HID*sizeof(float));
    printf("E77 OFFICIAL8 READY dir=%s prefix=%s\n",dir,prefix_path); fflush(stdout);
    return 0;
}

static void official8_feats(const float *emb48, float *feats48){
    memset(o8.x_in,0,O8_M*HID*sizeof(float));
    memcpy(o8.x_in,o8.prefix_emb,4*HID*sizeof(float));
    memcpy(o8.x_in+4*HID,emb48,AUDIO_OUT*sizeof(float));
    session_reset(&o8.S);
    forward_chunk(o8.L,&o8.S,o8.x_in,o8.h,o8.x1,o8.h2,o8.act,o8.ao,o8.ao_g,
                  o8.x_buf,o8.x_alt,o8.w_final,o8.cos_t,o8.sin_t,
                  0,O8_M,0,0,NULL,NULL,NULL);
    memcpy(feats48,o8.h+4*HID,AUDIO_OUT*sizeof(float));
}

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
    if(argc<7){
        printf("usage: %s <state_audio.rknn> <state_weights> <decision_dir> <e6_feat.bin> <e4b_dir> <prefix_emb.bin> [port]\n",argv[0]);
        return 1;
    }
    int port = argc>7 ? atoi(argv[7]) : 9000;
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
    if(official8_init(argv[5],argv[6])){printf("Official8 load FAIL\n");return 1;}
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
            float *feats=(float*)malloc(AUDIO_OUT*sizeof(float));
            memcpy(g_last_emb,emb,AUDIO_OUT*sizeof(float));
            official8_feats(emb,feats);
            memcpy(g_last_feats,feats,AUDIO_OUT*sizeof(float));
            free(emb);
            float out8[8],pr[6],mx=-1e30f,sum=0;
            sh_forward(&sh,feats,g_playing,g_since_play,0,out8);
            free(feats);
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
        } else if(strncmp(cmd,"SAVE_FEATS ",11)==0){
            const char *p=cmd+11;
            FILE *fp=fopen(p,"wb"); if(fp){fwrite(g_last_feats,sizeof(float),AUDIO_OUT,fp);fclose(fp);}
            char p2[512]; snprintf(p2,sizeof(p2),"%s.emb",p);
            fp=fopen(p2,"wb"); if(fp){fwrite(g_last_emb,sizeof(float),AUDIO_OUT,fp);fclose(fp);}
            fprintf(out,"SAVED %s\n",p);fflush(out);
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
