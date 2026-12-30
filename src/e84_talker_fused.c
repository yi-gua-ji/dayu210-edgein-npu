// E8.6b: board-side Talker with fused same-input GEMMs + preloaded norm weights.
// q/k/v -> one 4096-out RKNN, gate/up -> one 2*ffn-out RKNN, 15 residual heads -> one 30720-out RKNN.
// Usage: e84_talker_fused <e84_talker_dir> <feat6144.bin> <codes_out.bin>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include "rknn_api.h"
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}

#define HID 1024
#define QDIM 2048
#define KVDIM 1024
#define QKV 4096
#define HD 128
#define NQ 16
#define NKV 8
#define FFN 3072
#define RFFN 1664
#define NL 12
#define MAXKV 1600
#define MAXRK 128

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
#include "e89_codec_stream.h"
static int g_core=0, g_codec_core=1, g_codec_core2=2;
static int g_prof_on=0, g_cat=0;
static double g_prof[3], g_cat_ms[8], g_init_ms=0, g_load_ms=0; static long g_cat_cnt[8], g_rk_calls=0, g_init_cnt=0, g_load_cnt=0;
static float *load_f32(const char *dir, const char *name, size_t n){
    double t0=g_prof_on?now_ms():0;
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing %s\n",p);return NULL;}
    float *a=(float*)malloc(n*sizeof(float));
    if(fread(a,sizeof(float),n,f)!=n){fclose(f);free(a);printf("short %s\n",p);return NULL;}
    fclose(f); if(g_prof_on){g_load_ms+=now_ms()-t0; g_load_cnt++;}
    return a;
}
typedef struct { char name[128]; rknn_context ctx; rknn_tensor_mem *im,*om; int in_e,out_e;
                 int in_q,out_q,in_qnt,out_qnt,in_zp,out_zp,in_fl,out_fl;
                 float in_scale,out_scale; } RK;
static RK g_rk[MAXRK]; static int g_nrk=0;
static RK *rk_get(const char *dir, const char *name, int in_e, int out_e){
    for(int i=0;i<g_nrk;i++) if(strcmp(g_rk[i].name,name)==0) return &g_rk[i];
    if(g_nrk>=MAXRK){printf("too many rknn\n");return NULL;}
    double t0=g_prof_on?now_ms():0;
    char p[640]; snprintf(p,sizeof(p),"%s/%s.rknn",dir,name);
    RK *r=&g_rk[g_nrk++]; snprintf(r->name,sizeof(r->name),"%s",name);
    r->in_e=in_e; r->out_e=out_e;
    printf("E94 LOAD %s\n", p); fflush(stdout);
    int rr = rknn_init(&r->ctx,p,0,0,NULL);
    if(rr < 0) printf("E94 RKNN_INIT FAIL %s ret=%d\n",p,rr);
    if(rr<0 || rknn_set_core_mask(r->ctx,codec_core_mask(g_core))<0){
        printf("rknn_init FAIL %s\n",p);return NULL;
    }
    rknn_tensor_attr ia,oa; memset(&ia,0,sizeof(ia)); memset(&oa,0,sizeof(oa));
    ia.index=0; oa.index=0;
    rknn_query(r->ctx,RKNN_QUERY_INPUT_ATTR,&ia,sizeof(ia));
    rknn_query(r->ctx,RKNN_QUERY_OUTPUT_ATTR,&oa,sizeof(oa));
    r->in_qnt=ia.qnt_type; r->out_qnt=oa.qnt_type;
    r->in_q=(ia.type==RKNN_TENSOR_INT8);
    r->out_q=(oa.type==RKNN_TENSOR_INT8);
    r->in_scale=ia.scale; r->out_scale=oa.scale;
    r->in_zp=ia.zp; r->out_zp=oa.zp; r->in_fl=ia.fl; r->out_fl=oa.fl;
    size_t isz=ia.size_with_stride?ia.size_with_stride:in_e*(r->in_q?1:2);
    size_t osz=oa.size_with_stride?oa.size_with_stride:out_e*(r->out_q?1:2);
    r->im=rknn_create_mem(r->ctx,isz); r->om=rknn_create_mem(r->ctx,osz);
    rknn_set_io_mem(r->ctx,r->im,&ia); rknn_set_io_mem(r->ctx,r->om,&oa);
    if(g_prof_on){g_init_ms+=now_ms()-t0; g_init_cnt++;}
    if(getenv("E84_ATTR") && r->in_q && g_init_cnt<=2)
        printf("E84 ATTR %s in(t=%d,q=%d,s=%.6g,zp=%d,fl=%d) out(t=%d,q=%d,s=%.6g,zp=%d,fl=%d)\n",
               name,ia.type,ia.qnt_type,ia.scale,ia.zp,ia.fl,oa.type,oa.qnt_type,oa.scale,oa.zp,oa.fl);
    return r;
}
static inline int qround(float x){ return x>=0.0f?(int)floorf(x+0.5f):(int)ceilf(x-0.5f); }
static inline int clamp8(int q){ return q<-128?-128:(q>127?127:q); }
static void rk_run(RK *r, const float *in, float *out){
    double t0=g_prof_on?now_ms():0;
    if(r->in_q){
        signed char *ip=(signed char*)r->im->virt_addr;
        if(r->in_qnt==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC){
            float inv=1.0f/(r->in_scale>0?r->in_scale:1e-12f);
            for(int i=0;i<r->in_e;i++) ip[i]=(signed char)clamp8(qround(in[i]*inv)+r->in_zp);
        } else {
            float s=ldexpf(1.0f,r->in_fl);
            for(int i=0;i<r->in_e;i++) ip[i]=(signed char)clamp8(qround(in[i]*s));
        }
    } else {
        unsigned short *ip=(unsigned short*)r->im->virt_addr;
        for(int i=0;i<r->in_e;i++) ip[i]=f2half(in[i]);
    }
    double t1=g_prof_on?now_ms():0;
    rknn_run(r->ctx,NULL);
    double t2=g_prof_on?now_ms():0;
    if(r->out_q){
        signed char *op=(signed char*)r->om->virt_addr;
        if(r->out_qnt==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC){
            float s=r->out_scale; int zp=r->out_zp;
            for(int i=0;i<r->out_e;i++) out[i]=((float)op[i]-zp)*s;
        } else {
            float s=ldexpf(1.0f,-r->out_fl);
            for(int i=0;i<r->out_e;i++) out[i]=(float)op[i]*s;
        }
    } else {
        unsigned short *op=(unsigned short*)r->om->virt_addr;
        for(int i=0;i<r->out_e;i++) out[i]=half2f(op[i]);
    }
    if(g_prof_on){
        double t3=now_ms();
        g_prof[0]+=t1-t0; g_prof[1]+=t2-t1; g_prof[2]+=t3-t2;
        g_cat_ms[g_cat]+=t3-t0; g_cat_cnt[g_cat]++; g_rk_calls++;
    }
}
static void rmsnorm(const float *x, const float *w, float *o, int n){
    float s=0; for(int i=0;i<n;i++) s+=x[i]*x[i];
    s=1.0f/sqrtf(s/n+1e-6f);
    for(int i=0;i<n;i++) o[i]=x[i]*s*w[i];
}
static void apply_rope(float *x, int nheads, int pos){
    float cs[HD/2], sn[HD/2];
    for(int i=0;i<HD/2;i++){
        float a=(float)pos*powf(1e6f,-2.0f*i/(float)HD);
        cs[i]=cosf(a); sn[i]=sinf(a);
    }
    for(int h=0;h<nheads;h++){
        float *p=x+h*HD;
        for(int i=0;i<HD/2;i++){
            float a=p[i],b=p[i+HD/2];
            p[i]=a*cs[i]-b*sn[i];
            p[i+HD/2]=b*cs[i]+a*sn[i];
        }
    }
}
static float dotf(const float *a,const float *b,int n){float s=0;for(int i=0;i<n;i++)s+=a[i]*b[i];return s;}

typedef struct { float *kc,*vc; int len; } Cache;
typedef struct { float *wln,*wpl,*wq,*wk; } NormSet;
static NormSet WN[2][NL];
static float *qkv_buf, *gu_buf, *lg_buf;

static void load_norms(const char *dir){
    for(int r=0;r<2;r++){
        const char *wpfx = r ? "w_residual_predictor_backbone_layers_" : "w_backbone_layers_";
        for(int l=0;l<(r?2:NL);l++){
            char nm[128];
            snprintf(nm,sizeof(nm),"%s%d_input_layernorm_weight",wpfx,l); WN[r][l].wln=load_f32(dir,nm,HID);
            snprintf(nm,sizeof(nm),"%s%d_post_attention_layernorm_weight",wpfx,l); WN[r][l].wpl=load_f32(dir,nm,HID);
            snprintf(nm,sizeof(nm),"%s%d_self_attn_q_norm_weight",wpfx,l); WN[r][l].wq=load_f32(dir,nm,HD);
            snprintf(nm,sizeof(nm),"%s%d_self_attn_k_norm_weight",wpfx,l); WN[r][l].wk=load_f32(dir,nm,HD);
        }
    }
}

// One token through one Qwen3 layer; fused qkv and gate_up RKNN calls.
static void qwen_step(const char *dir, int layer, int rpred, Cache *C,
                      float *x, int pos){
    char tag[96];
    const char *pfx = rpred ? "T_residual_predictor_backbone_layers_" : "T_backbone_layers_";
    const char *fpfx = rpred ? "F_rp_L" : "F_backbone_L";
    const int ffn = rpred ? RFFN : FFN;
    NormSet *W = &WN[rpred?1:0][layer];
    float xn[HID],q[QDIM],k[KVDIM],v[KVDIM],att[QDIM],o[HID],act[ffn],d[HID];
    float *gu=gu_buf;
    rmsnorm(x,W->wln,xn,HID);
    g_cat=1;
    snprintf(tag,sizeof(tag),"%s%02d_qkv",fpfx,layer); rk_run(rk_get(dir,tag,HID,QKV),xn,qkv_buf);
    memcpy(q,qkv_buf,QDIM*sizeof(float));
    memcpy(k,qkv_buf+QDIM,KVDIM*sizeof(float));
    memcpy(v,qkv_buf+QDIM+KVDIM,KVDIM*sizeof(float));
    for(int h=0;h<NQ;h++) rmsnorm(q+h*HD,W->wq,q+h*HD,HD);
    for(int h=0;h<NKV;h++) rmsnorm(k+h*HD,W->wk,k+h*HD,HD);
    apply_rope(q,NQ,pos); apply_rope(k,NKV,pos);
    if(!rpred && layer==0 && pos==9 && getenv("E84_DBG")){
        const char *tags[4]={"QN","QK","KK","VV"};
        const float *ptrs[4]={xn,q,k,v};
        const int lens[4]={HID,QDIM,KVDIM,KVDIM};
        for(int z=0;z<4;z++){
            char pp[128]; snprintf(pp,sizeof(pp),"/data/local/tmp/rkllm-npu/e84_%s00.bin",tags[z]);
            FILE *df=fopen(pp,"wb"); if(df){fwrite(ptrs[z],sizeof(float),lens[z],df);fclose(df);}
        }
    }
    int t=C->len++;
    memcpy(C->kc+(size_t)t*KVDIM,k,KVDIM*sizeof(float));
    memcpy(C->vc+(size_t)t*KVDIM,v,KVDIM*sizeof(float));
    int tot=t+1;
    for(int h=0;h<NQ;h++){
        const float *qh=q+h*HD; int kh=h/(NQ/NKV);
        float sc[MAXKV],mx=-1e30f;
        for(int s=0;s<tot;s++){
            sc[s]=dotf(qh,C->kc+(size_t)s*KVDIM+kh*HD,HD)*(1.0f/sqrtf((float)HD));
            if(sc[s]>mx)mx=sc[s];
        }
        float sum=0; for(int s=0;s<tot;s++){sc[s]=expf(sc[s]-mx);sum+=sc[s];}
        if(!rpred && layer==0 && pos==9 && getenv("E84_DBG") && (h==0||h==2)){
            char pp[128]; snprintf(pp,sizeof(pp),"/data/local/tmp/rkllm-npu/e84_SC%d.bin",h);
            FILE *df=fopen(pp,"wb");
            if(df){for(int s=0;s<tot;s++){float v=sc[s]/sum;fwrite(&v,sizeof(float),1,df);}fclose(df);}
        }
        float *oh=att+h*HD; memset(oh,0,HD*sizeof(float));
        for(int s=0;s<tot;s++){
            float p=sc[s]/sum; const float *vh=C->vc+(size_t)s*KVDIM+kh*HD;
            for(int i=0;i<HD;i++) oh[i]+=p*vh[i];
        }
    }
    if(!rpred && layer==0 && pos==9 && getenv("E84_DBG")){
        FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_ATT00.bin","wb");
        if(df){fwrite(att,sizeof(float),QDIM,df);fclose(df);}
    }
    g_cat=2;
    snprintf(tag,sizeof(tag),"%s%d_self_attn_o_proj",pfx,layer); rk_run(rk_get(dir,tag,QDIM,HID),att,o);
    if(!rpred && layer==0 && pos==9 && getenv("E84_DBG")){
        FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_O00.bin","wb");
        if(df){fwrite(o,sizeof(float),HID,df);fclose(df);}
    }
    for(int i=0;i<HID;i++) x[i]+=o[i];
    if(!rpred && layer==0 && pos==9 && getenv("E84_DBG")){
        FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_A00.bin","wb");
        if(df){fwrite(x,sizeof(float),HID,df);fclose(df);}
    }
    rmsnorm(x,W->wpl,xn,HID);
    g_cat=3;
    snprintf(tag,sizeof(tag),"%s%02d_gate_up",fpfx,layer); rk_run(rk_get(dir,tag,HID,2*ffn),xn,gu);
    for(int i=0;i<ffn;i++) act[i]=gu[i]/(1.0f+expf(-gu[i]))*gu[ffn+i];
    g_cat=4;
    snprintf(tag,sizeof(tag),"%s%d_mlp_down_proj",pfx,layer); rk_run(rk_get(dir,tag,ffn,HID),act,d);
    for(int i=0;i<HID;i++) x[i]+=d[i];
    if(!rpred && pos==9 && getenv("E84_DBG")){
        char p[128]; snprintf(p,sizeof(p),"/data/local/tmp/rkllm-npu/e84_L%02d.bin",layer);
        FILE *df=fopen(p,"wb"); if(df){fwrite(x,sizeof(float),HID,df);fclose(df);}
    }
    if(rpred && pos==1 && getenv("E84_DBG")){
        char p[128]; snprintf(p,sizeof(p),"/data/local/tmp/rkllm-npu/e84_rp_L%02d.bin",layer);
        FILE *df=fopen(p,"wb"); if(df){fwrite(x,sizeof(float),HID,df);fclose(df);}
    }
}
static void forward_tokens(const char *dir, int rpred, Cache *Cs, const float *in, int ntok, int pos0, float *last){
    for(int t=0;t<ntok;t++){
        memcpy(last,in+(size_t)t*HID,HID*sizeof(float));
        for(int l=0;l<(rpred?2:NL);l++) qwen_step(dir,l,rpred,&Cs[l],last,pos0+t);
    }
}

#define SMAXB 2
#define MAXF 64
typedef struct {
    CodecN cd[2]; int B, init_ok, nc;
    int ready[SMAXB], done[SMAXB], slot;
    int codes[SMAXB][4*16];
    float pcm[SMAXB][4*1920];
    int fr_ready[MAXF], fr_done[MAXF], fr_codes[MAXF][16], fr_flush;
    float fr_pcm[MAXF][1920];
    pthread_mutex_t mu; pthread_cond_t cv;
    int stop; FILE *fp;
    double t0, first_audio_ms, codec_sum; int blocks;
} StreamCtx;
static void *codec_thread(void *p){
    StreamCtx *s=(StreamCtx*)p;
    int cur=0;
    for(;;){
        pthread_mutex_lock(&s->mu);
        while(!s->stop && !s->ready[cur]) pthread_cond_wait(&s->cv,&s->mu);
        if(s->stop && !s->ready[cur]){pthread_mutex_unlock(&s->mu);break;}
        s->ready[cur]=0;
        int B=s->B, cb[4*16];
        memcpy(cb,s->codes[cur],B*16*sizeof(int));
        pthread_mutex_unlock(&s->mu);
        double tc=now_ms();
        codecn_run(&s->cd[0],cb,s->pcm[cur]);
        double dc=now_ms()-tc;
        fwrite(s->pcm[cur],sizeof(float),B*1920,s->fp); fflush(s->fp);
        pthread_mutex_lock(&s->mu);
        s->codec_sum+=dc; s->blocks++;
        if(s->first_audio_ms<0) s->first_audio_ms=now_ms()-s->t0;
        s->done[cur]=1;
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
        cur^=1;
    }
    return NULL;
}
typedef struct { StreamCtx *s; int tid; } CodecArg;
static void *codec_frame_thread(void *p){
    CodecArg *a=(CodecArg*)p; StreamCtx *s=a->s; int tid=a->tid;
    int fr=tid;
    for(;;){
        pthread_mutex_lock(&s->mu);
        while(!s->stop && !s->fr_ready[fr]) pthread_cond_wait(&s->cv,&s->mu);
        if(s->stop && !s->fr_ready[fr]){pthread_mutex_unlock(&s->mu);break;}
        s->fr_ready[fr]=0;
        int cb[16]; memcpy(cb,s->fr_codes[fr],16*sizeof(int));
        pthread_mutex_unlock(&s->mu);
        double tc=now_ms();
        codecn_run(&s->cd[tid],cb,s->fr_pcm[fr]);
        double dc=now_ms()-tc;
        pthread_mutex_lock(&s->mu);
        s->codec_sum+=dc; s->blocks++;
        if(s->first_audio_ms<0) s->first_audio_ms=now_ms()-s->t0;
        s->fr_done[fr]=1;
        pthread_cond_broadcast(&s->cv);
        pthread_mutex_unlock(&s->mu);
        fr+=2;
    }
    return NULL;
}

#ifndef E10_NO_MAIN
int main(int argc,char**argv){
    if(argc<4){printf("usage: %s <e84_talker_dir> <feat6144.bin> <codes_out.bin>\n",argv[0]);return 1;}
    g_prof_on = getenv("E84_PROF")!=NULL;
    g_core = getenv("E810_CORE")?atoi(getenv("E810_CORE")):0;
    g_codec_core = getenv("E810_CODEC_CORE")?atoi(getenv("E810_CODEC_CORE")):1;
    g_codec_core2 = getenv("E810_CODEC_CORE2")?atoi(getenv("E810_CODEC_CORE2")):2;
    const char *dir=argv[1];
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("missing feat\n");return 1;}
    float feat[6144]; if(fread(feat,sizeof(float),6144,f)!=6144){printf("short feat\n");return 1;}
    fclose(f);
    load_norms(dir);
    float *wnorm=load_f32(dir,"w_backbone_norm_weight",HID);
    float *wrnorm=load_f32(dir,"w_residual_predictor_backbone_norm_weight",HID);
    float *prefix=load_f32(dir,"w_prefix",9*HID);
    float *cbos=load_f32(dir,"w_codec_bos",HID);
    float *emb[16]; char nm[128];
    for(int i=0;i<16;i++){snprintf(nm,sizeof(nm),"w_codec_history_embeddings_%d_weight",i);emb[i]=load_f32(dir,nm,2048*HID);}
    RK *rtext=rk_get(dir,"T_text_embedding_proj",6144,HID);
    RK *rq0=rk_get(dir,"T_q0_head",HID,2048);
    RK *reos=rk_get(dir,"T_codec_eos_head",HID,1);
    RK *rheads=rk_get(dir,"F_res_heads",HID,15*2048);
    qkv_buf=(float*)malloc(QKV*sizeof(float));
    gu_buf=(float*)malloc(2*FFN*sizeof(float));
    lg_buf=(float*)malloc(15*2048*sizeof(float));
    Cache C[NL], RC[2]; memset(C,0,sizeof(C)); memset(RC,0,sizeof(RC));
    for(int l=0;l<NL;l++){
        C[l].kc=(float*)calloc((size_t)MAXKV*KVDIM,sizeof(float));
        C[l].vc=(float*)calloc((size_t)MAXKV*KVDIM,sizeof(float));
    }
    for(int l=0;l<2;l++){
        RC[l].kc=(float*)calloc((size_t)16*KVDIM,sizeof(float));
        RC[l].vc=(float*)calloc((size_t)16*KVDIM,sizeof(float));
    }
    float text[HID], inp[10*HID], h[HID], ql[2048], el[1];
    g_cat=0; rk_run(rtext,feat,text);
    if(getenv("E84_DBG")){
        FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_text.bin","wb");
        if(df){fwrite(text,sizeof(float),HID,df);fclose(df);}
    }
    const char *codec_path = getenv("E89_CODEC_RKNN");
    int B = getenv("E89_CODEC_FRAMES")?atoi(getenv("E89_CODEC_FRAMES")):1;
    int threaded = getenv("E810_THREAD")!=NULL;
    int frame_par = getenv("E810_FRAME_PAR")!=NULL;
    StreamCtx sx; memset(&sx,0,sizeof(sx));
    pthread_t cth[2]; int cth_on=0; CodecArg ca[2];
    if(codec_path){
        if(B<1||B>4){printf("bad E89_CODEC_FRAMES\n");return 1;}
        sx.B=B; sx.nc=frame_par?2:1;
        int nb=frame_par?1:B;
        for(int k=0;k<sx.nc;k++){
            int cc = threaded?(k==0?g_codec_core:g_codec_core2):0;
            if(codecn_init(&sx.cd[k], codec_path, nb, cc)!=0){
                printf("E89 codec init FAIL %s core%d\n",codec_path,cc);return 1;
            }
        }
        sx.init_ok=1; sx.first_audio_ms=-1;
        sx.fp=fopen("/data/local/tmp/rkllm-npu/e89_stream_pcm.bin","wb");
        pthread_mutex_init(&sx.mu,NULL); pthread_cond_init(&sx.cv,NULL);
        if(threaded){
            if(frame_par){
                for(int k=0;k<2;k++){ca[k].s=&sx;ca[k].tid=k;
                    pthread_create(&cth[k],NULL,codec_frame_thread,&ca[k]);}
                cth_on=2;
            } else {pthread_create(&cth[0],NULL,codec_thread,&sx);cth_on=1;}
        }
    }
    if(getenv("E84_WARMUP")){
        for(int r=0;r<2;r++){
            const char *pfx = r ? "T_residual_predictor_backbone_layers_" : "T_backbone_layers_";
            const char *fpfx = r ? "F_rp_L" : "F_backbone_L";
            for(int l=0;l<(r?2:NL);l++){
                char tag[96]; int ffn = r ? RFFN : FFN;
                snprintf(tag,sizeof(tag),"%s%02d_qkv",fpfx,l); rk_get(dir,tag,HID,QKV);
                snprintf(tag,sizeof(tag),"%s%02d_gate_up",fpfx,l); rk_get(dir,tag,HID,2*ffn);
                snprintf(tag,sizeof(tag),"%s%d_self_attn_o_proj",pfx,l); rk_get(dir,tag,QDIM,HID);
                snprintf(tag,sizeof(tag),"%s%d_mlp_down_proj",pfx,l); rk_get(dir,tag,ffn,HID);
            }
        }
    }
    float *pkc[NL]={0}, *pvc[NL]={0};
    if(getenv("E84_PREFIX_CACHE")){
        for(int l=0;l<NL;l++) C[l].len=0;
        forward_tokens(dir,0,C,prefix,9,0,h);
        for(int l=0;l<NL;l++){
            pkc[l]=(float*)malloc(9*KVDIM*sizeof(float));
            pvc[l]=(float*)malloc(9*KVDIM*sizeof(float));
            memcpy(pkc[l],C[l].kc,9*KVDIM*sizeof(float));
            memcpy(pvc[l],C[l].vc,9*KVDIM*sizeof(float));
        }
    }
    double first_audio_ms=-1, codec_sum=0;
    double t_start = now_ms();
    sx.t0 = t_start;
    int buf_cnt = 0, codec_done = 0; double talker_sum = 0;
    int nframes = getenv("E84_FRAMES") ? atoi(getenv("E84_FRAMES")) : 8;
    if(nframes < 1) nframes = 1;
    int *codes_all = (int*)calloc((size_t)nframes*16, sizeof(int));
    int prev[16] = {0};
    float r_in[2*HID], last[HID], sum[HID], frame_in[HID];
    const int gs[5]={1,2,4,7,11}, ge[5]={2,4,7,11,16};
    for(int fr=0; fr<nframes; fr++){
        double t_fr=now_ms();
        if(fr==0){
            if(pkc[0]){
                for(int l=0;l<NL;l++){
                    memcpy(C[l].kc,pkc[l],9*KVDIM*sizeof(float));
                    memcpy(C[l].vc,pvc[l],9*KVDIM*sizeof(float));
                    C[l].len=9;
                }
                for(int i=0;i<HID;i++) inp[i]=cbos[i]+text[i];
                forward_tokens(dir,0,C,inp,1,9,h);
            } else {
                memcpy(inp,prefix,9*HID*sizeof(float));
                for(int i=0;i<HID;i++) inp[9*HID+i]=cbos[i]+text[i];
                forward_tokens(dir,0,C,inp,10,0,h);
            }
        } else {
            memset(frame_in,0,HID*sizeof(float));
            for(int c=0;c<16;c++){
                float *e=emb[c]+(size_t)prev[c]*HID;
                for(int i=0;i<HID;i++) frame_in[i]+=e[i];
            }
            for(int i=0;i<HID;i++) frame_in[i]+=text[i];
            forward_tokens(dir,0,C,frame_in,1,9+fr,h);
        }
        rmsnorm(h,wnorm,h,HID);
        if(fr==0 && getenv("E84_DBG")){
            FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_hidden.bin","wb");
            if(df){fwrite(h,sizeof(float),HID,df);fclose(df);}
        }
        g_cat=0; rk_run(rq0,h,ql); rk_run(reos,h,el);
        int q0=0; for(int i=1;i<2048;i++) if(ql[i]>ql[q0])q0=i;
        int *codes = codes_all + fr*16; codes[0]=q0;
        for(int l=0;l<2;l++) RC[l].len=0;
        memcpy(r_in,h,HID*sizeof(float));
        memcpy(r_in+HID,emb[0]+(size_t)q0*HID,HID*sizeof(float));
        forward_tokens(dir,1,RC,r_in,2,0,last);
        rmsnorm(last,wrnorm,last,HID);
        if(fr==0 && getenv("E84_DBG")){
            FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_rp_in.bin","wb");
            if(df){fwrite(r_in,sizeof(float),2*HID,df);fclose(df);}
            df=fopen("/data/local/tmp/rkllm-npu/e84_rp_last.bin","wb");
            if(df){fwrite(last,sizeof(float),HID,df);fclose(df);}
        }
        g_cat=5; rk_run(rheads,last,lg_buf);
        for(int k=0;k<5;k++){
            memset(sum,0,HID*sizeof(float));
            for(int c=gs[k];c<ge[k];c++){
                const float *lg=lg_buf+(size_t)(c-1)*2048;
                int best=0; for(int i=1;i<2048;i++) if(lg[i]>lg[best])best=i;
                codes[c]=best;
                float *e=emb[c]+(size_t)best*HID;
                for(int i=0;i<HID;i++) sum[i]+=e[i];
            }
            if(k<4){
                forward_tokens(dir,1,RC,sum,1,2+k,last);
                rmsnorm(last,wrnorm,last,HID);
            }
        }
        memcpy(prev,codes,16*sizeof(int));
        talker_sum += now_ms()-t_fr;
        printf("E84 FRAME %d q0=%d eos=%.4f hidden_norm=%.4f talker_ms=%.1f\n",
               fr,q0,el[0],sqrtf(dotf(h,h,HID)),now_ms()-t_fr);fflush(stdout);
        if(sx.init_ok){
            if(frame_par && threaded){
                pthread_mutex_lock(&sx.mu);
                memcpy(sx.fr_codes[fr],codes,16*sizeof(int));
                sx.fr_ready[fr]=1;
                pthread_cond_broadcast(&sx.cv);
                while(sx.fr_flush<nframes && sx.fr_done[sx.fr_flush]){
                    fwrite(sx.fr_pcm[sx.fr_flush],sizeof(float),1920,sx.fp);
                    sx.fr_flush++;
                }
                pthread_mutex_unlock(&sx.mu);
            } else if(!threaded){
                double tc=now_ms();
                static int cb[4*16]; static float pcm[4*1920];
                memcpy(cb,codes,B*16*sizeof(int));
                codecn_run(&sx.cd[0],cb,pcm);
                fwrite(pcm,sizeof(float),B*1920,sx.fp); fflush(sx.fp);
                double dc=now_ms()-tc; codec_sum+=dc; codec_done++;
                if(codec_done==1) first_audio_ms=now_ms()-t_start;
            } else {
                int slot=sx.slot;
                pthread_mutex_lock(&sx.mu);
                while(sx.done[slot]) pthread_cond_wait(&sx.cv,&sx.mu);
                memcpy(sx.codes[slot]+buf_cnt*16,codes,16*sizeof(int));
                buf_cnt++;
                if(buf_cnt==B){
                    sx.ready[slot]=1; sx.done[slot]=0;
                    pthread_cond_broadcast(&sx.cv);
                    sx.slot^=1; buf_cnt=0;
                }
                pthread_mutex_unlock(&sx.mu);
            }
        }
    }
    if(sx.init_ok){
        if(cth_on){
            pthread_mutex_lock(&sx.mu); sx.stop=1; pthread_cond_broadcast(&sx.cv); pthread_mutex_unlock(&sx.mu);
            for(int k=0;k<cth_on;k++) pthread_join(cth[k],NULL);
            if(frame_par){
                while(sx.fr_flush<nframes && sx.fr_done[sx.fr_flush]){
                    fwrite(sx.fr_pcm[sx.fr_flush],sizeof(float),1920,sx.fp);
                    sx.fr_flush++;
                }
            }
            fclose(sx.fp);
            printf("E810 %s DONE frames=%d B=%d core_talker=%d core_codec=%d/%d first_audio_ms=%.1f "
                   "codec_total_ms=%.1f blocks=%d talker_sum_ms=%.1f\n",
                   frame_par?"FRAMEPAR":"PAR",nframes,B,g_core,g_codec_core,g_codec_core2,
                   sx.first_audio_ms,sx.codec_sum,sx.blocks,talker_sum);
        } else {
            fclose(sx.fp);
            printf("E89 STREAM DONE frames=%d B=%d first_audio_ms=%.1f codec_total_ms=%.1f codec_avg_ms=%.1f\n",
                   nframes,B,first_audio_ms,codec_sum,
                   codec_done?codec_sum/codec_done:0);
        }
    }
    FILE *fo=fopen(argv[3],"wb"); fwrite(codes_all,sizeof(int),(size_t)nframes*16,fo); fclose(fo);
    if(getenv("E84_DBG")){
        FILE *df=fopen("/data/local/tmp/rkllm-npu/e84_rp_codes.bin","wb");
        if(df){fwrite(codes_all,sizeof(int),16,df);fclose(df);}
    }
    double total_ms=now_ms()-t_start;
    printf("E84 FUSED DONE frames=%d total_ms=%.1f rtf_talker=%.3f\n",nframes,total_ms,
           total_ms/1000.0/(nframes*0.08));
    if(g_prof_on){
        const char *cn[6]={"misc","qkv","o_proj","gate_up","down","res_heads"};
        double sum_rk=0; for(int i=0;i<6;i++) sum_rk+=g_cat_ms[i];
        printf("E84 PROF rk_calls=%ld rk_total=%.1f (%.1f%%) cpu_other=%.1f (%.1f%%)\n",
               g_rk_calls,sum_rk,100.0*sum_rk/total_ms,total_ms-sum_rk,100.0*(total_ms-sum_rk)/total_ms);
        printf("E84 PROF split: f2half=%.1f rknn_run=%.1f half2f=%.1f\n",g_prof[0],g_prof[1],g_prof[2]);
        printf("E84 PROF lazy_init: cnt=%ld ms=%.1f (%.1f%%)  load_f32: cnt=%ld ms=%.1f (%.1f%%)\n",
               g_init_cnt,g_init_ms,100.0*g_init_ms/total_ms,g_load_cnt,g_load_ms,100.0*g_load_ms/total_ms);
        for(int i=0;i<6;i++) printf("E84 PROF cat[%s] cnt=%ld ms=%.1f (%.1f%%)\n",
               cn[i],g_cat_cnt[i],g_cat_ms[i],100.0*g_cat_ms[i]/total_ms);
    }
    return 0;
}
#endif /* E10_NO_MAIN */

/* ============================================================================
 * E10 library API: persistent Talker + Codec streaming (one frame per call).
 * Built with -DE10_LIB -DE10_NO_MAIN, linked into e10_resident.
 * ============================================================================ */
#ifdef E10_LIB
typedef struct {
    char dir[640];
    float *wnorm, *wrnorm, *prefix, *cbos;
    float *emb[16];
    RK *rtext, *rq0, *reos, *rheads;
    Cache C[NL], RC[2];
    float *pkc[NL], *pvc[NL];
    int fr, has_codec;
    CodecN cd;
    int prev[16];
    float text[HID], inp[10*HID], h[HID], ql[2048], el[1];
    float r_in[2*HID], last[HID], sum[HID], frame_in[HID], lg[15*2048];
} TalkerSt;
static TalkerSt TK84;
static const int E84_GS[5]={1,2,4,7,11}, E84_GE[5]={2,4,7,11,16};

int e84_init(const char *dir, const char *codec_path, int core_talker,
             int core_codec, int codec_frames, int preload){
    memset(&TK84,0,sizeof(TK84));
    snprintf(TK84.dir,sizeof(TK84.dir),"%s",dir);
    g_core=core_talker; g_codec_core=core_codec;
    load_norms(dir);
    TK84.wnorm=load_f32(dir,"w_backbone_norm_weight",HID);
    TK84.wrnorm=load_f32(dir,"w_residual_predictor_backbone_norm_weight",HID);
    TK84.prefix=load_f32(dir,"w_prefix",9*HID);
    TK84.cbos=load_f32(dir,"w_codec_bos",HID);
    char nm[128];
    for(int i=0;i<16;i++){
        snprintf(nm,sizeof(nm),"w_codec_history_embeddings_%d_weight",i);
        TK84.emb[i]=load_f32(dir,nm,2048*HID);
    }
    TK84.rtext=rk_get(dir,"T_text_embedding_proj",6144,HID);
    TK84.rq0=rk_get(dir,"T_q0_head",HID,2048);
    TK84.reos=rk_get(dir,"T_codec_eos_head",HID,1);
    TK84.rheads=rk_get(dir,"F_res_heads",HID,15*2048);
    qkv_buf=(float*)malloc(QKV*sizeof(float));
    gu_buf=(float*)malloc(2*FFN*sizeof(float));
    lg_buf=(float*)malloc(15*2048*sizeof(float));
    for(int l=0;l<NL;l++){
        TK84.C[l].kc=(float*)calloc((size_t)MAXKV*KVDIM,sizeof(float));
        TK84.C[l].vc=(float*)calloc((size_t)MAXKV*KVDIM,sizeof(float));
    }
    for(int l=0;l<2;l++){
        TK84.RC[l].kc=(float*)calloc((size_t)16*KVDIM,sizeof(float));
        TK84.RC[l].vc=(float*)calloc((size_t)16*KVDIM,sizeof(float));
    }
    /* preload all 177 subgraphs at startup unless sharing NPU memory with M=64 prefill */
    if(preload) for(int r=0;r<2;r++){
        const char *pfx = r ? "T_residual_predictor_backbone_layers_" : "T_backbone_layers_";
        const char *fpfx = r ? "F_rp_L" : "F_backbone_L";
        for(int l=0;l<(r?2:NL);l++){
            char tag[96]; int ffn = r ? RFFN : FFN;
            snprintf(tag,sizeof(tag),"%s%02d_qkv",fpfx,l); rk_get(dir,tag,HID,QKV);
            snprintf(tag,sizeof(tag),"%s%02d_gate_up",fpfx,l); rk_get(dir,tag,HID,2*ffn);
            snprintf(tag,sizeof(tag),"%s%d_self_attn_o_proj",pfx,l); rk_get(dir,tag,QDIM,HID);
            snprintf(tag,sizeof(tag),"%s%d_mlp_down_proj",pfx,l); rk_get(dir,tag,ffn,HID);
        }
    }
    for(int l=0;l<NL;l++) TK84.C[l].len=0;
    forward_tokens(dir,0,TK84.C,TK84.prefix,9,0,TK84.h);
    for(int l=0;l<NL;l++){
        TK84.pkc[l]=(float*)malloc(9*KVDIM*sizeof(float));
        TK84.pvc[l]=(float*)malloc(9*KVDIM*sizeof(float));
        memcpy(TK84.pkc[l],TK84.C[l].kc,9*KVDIM*sizeof(float));
        memcpy(TK84.pvc[l],TK84.C[l].vc,9*KVDIM*sizeof(float));
    }
    if(codec_path){
        if(codecn_init(&TK84.cd,codec_path,codec_frames,core_codec)!=0){
            printf("E84_INIT codec FAIL %s\n",codec_path); return 1;
        }
        TK84.has_codec=1;
    }
    TK84.fr=0;
    printf("E84 TALKER READY core=%d codec_core=%d codec=%d\n",g_core,core_codec,TK84.has_codec);
    fflush(stdout);
    return 0;
}

void e84_reset(void){
    TK84.fr=0; memset(TK84.prev,0,sizeof(TK84.prev));
    for(int l=0;l<NL;l++){
        memcpy(TK84.C[l].kc,TK84.pkc[l],9*KVDIM*sizeof(float));
        memcpy(TK84.C[l].vc,TK84.pvc[l],9*KVDIM*sizeof(float));
        TK84.C[l].len=9;
    }
    for(int l=0;l<2;l++) TK84.RC[l].len=0;
}

/* Push one 6144-dim E6 feat -> produce 16 RVQ codes and (if enabled) 1920 PCM samples.
 * pcm_out: optional float[1920] buffer for 1-frame codec. */
double e84_frame(const float *feat6144, int *codes, float *pcm_out){
    double t0=now_ms();
    const char *dir=TK84.dir;
    if(TK84.fr==0){
        g_cat=0; rk_run(TK84.rtext,feat6144,TK84.text);
        e84_reset();
        for(int i=0;i<HID;i++) TK84.inp[i]=TK84.cbos[i]+TK84.text[i];
        forward_tokens(dir,0,TK84.C,TK84.inp,1,9,TK84.h);
    }else{
        memset(TK84.frame_in,0,HID*sizeof(float));
        for(int c=0;c<16;c++){
            const float *e=TK84.emb[c]+(size_t)TK84.prev[c]*HID;
            for(int i=0;i<HID;i++) TK84.frame_in[i]+=e[i];
        }
        for(int i=0;i<HID;i++) TK84.frame_in[i]+=TK84.text[i];
        forward_tokens(dir,0,TK84.C,TK84.frame_in,1,9+TK84.fr,TK84.h);
    }
    rmsnorm(TK84.h,TK84.wnorm,TK84.h,HID);
    g_cat=0; rk_run(TK84.rq0,TK84.h,TK84.ql); rk_run(TK84.reos,TK84.h,TK84.el);
    int q0=0; for(int i=1;i<2048;i++) if(TK84.ql[i]>TK84.ql[q0])q0=i;
    codes[0]=q0;
    for(int l=0;l<2;l++) TK84.RC[l].len=0;
    memcpy(TK84.r_in,TK84.h,HID*sizeof(float));
    memcpy(TK84.r_in+HID,TK84.emb[0]+(size_t)q0*HID,HID*sizeof(float));
    forward_tokens(dir,1,TK84.RC,TK84.r_in,2,0,TK84.last);
    rmsnorm(TK84.last,TK84.wrnorm,TK84.last,HID);
    g_cat=5; rk_run(TK84.rheads,TK84.last,TK84.lg);
    for(int k=0;k<5;k++){
        memset(TK84.sum,0,HID*sizeof(float));
        for(int c=E84_GS[k];c<E84_GE[k];c++){
            const float *lg=TK84.lg+(size_t)(c-1)*2048;
            int best=0; for(int i=1;i<2048;i++) if(lg[i]>lg[best])best=i;
            codes[c]=best;
            const float *e=TK84.emb[c]+(size_t)best*HID;
            for(int i=0;i<HID;i++) TK84.sum[i]+=e[i];
        }
        if(k<4){
            forward_tokens(dir,1,TK84.RC,TK84.sum,1,2+k,TK84.last);
            rmsnorm(TK84.last,TK84.wrnorm,TK84.last,HID);
        }
    }
    memcpy(TK84.prev,codes,16*sizeof(int));
    if(TK84.has_codec && pcm_out) codecn_run(&TK84.cd,codes,pcm_out);
    TK84.fr++;
    return now_ms()-t0;
}
#endif /* E10_LIB */
