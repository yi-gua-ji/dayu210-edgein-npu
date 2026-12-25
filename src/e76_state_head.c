// E7.6-B: StateHead (37 tensors) + DecisionHead C inference on raw 48x2048 audio vectors.
// Usage: e76_state_head <weights_dir> <audio_embed.bin> [decision_dir] [state_out.bin]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "e73_decision.h"

#define SV 48
#define SD 256
#define SH 4
#define SK 64
#define SFF 1024

static float *sh_rf(const char *dir, const char *name, size_t n) {
    char p[640]; snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb"); if (!f) { printf("SH missing %s\n", p); return NULL; }
    float *a = (float *)malloc(n * sizeof(float));
    if (fread(a, sizeof(float), n, f) != n) { fclose(f); free(a); return NULL; }
    fclose(f); return a;
}
#define LOAD(m, f, n) do { (m)->f = sh_rf(dir, #f, (n)); if (!(m)->f) return 1; } while (0)
#define LOADP(m, f, n, fn) do { (m)->f = sh_rf(dir, fn, (n)); if (!(m)->f) return 1; } while (0)
typedef struct { float *iqw,*iqb,*ow,*ob,*n1w,*n1b,*l1w,*l1b,*l2w,*l2b,*n2w,*n2b; } SLayer;
typedef struct {
    float *inp0_w,*inp0_b,*inp1_w,*inp1_b,*cls,*pos,*flag,*since,*since_bc;
    SLayer L[2];
    float *out0_w,*out0_b,*out1_w,*out1_b;
} StateHead;

static int sh_load(StateHead *m, const char *dir) {
    memset(m, 0, sizeof(*m));
    LOAD(m,inp0_w,DHID); LOAD(m,inp0_b,DHID);
    LOAD(m,inp1_w,(size_t)SD*DHID); LOAD(m,inp1_b,SD);
    LOAD(m,cls,SD); LOAD(m,pos,(size_t)(SV+1)*SD);
    LOAD(m,flag,(size_t)2*SD); LOAD(m,since,(size_t)52*SD); LOAD(m,since_bc,(size_t)51*SD);
    for (int l = 0; l < 2; l++) {
        char p[64]; SLayer *L = &m->L[l];
        #define LN(k) snprintf(p,sizeof(p),"enc_layers_%d_%s",l,k)
        LN("self_attn_in_proj_weight"); LOADP(L,iqw,(size_t)3*SD*SD,p);
        LN("self_attn_in_proj_bias");   LOADP(L,iqb,3*SD,p);
        LN("self_attn_out_proj_weight");LOADP(L,ow,(size_t)SD*SD,p);
        LN("self_attn_out_proj_bias");  LOADP(L,ob,SD,p);
        LN("norm1_weight"); LOADP(L,n1w,SD,p); LN("norm1_bias"); LOADP(L,n1b,SD,p);
        LN("linear1_weight");LOADP(L,l1w,(size_t)SFF*SD,p); LN("linear1_bias");LOADP(L,l1b,SFF,p);
        LN("linear2_weight");LOADP(L,l2w,(size_t)SD*SFF,p); LN("linear2_bias");LOADP(L,l2b,SD,p);
        LN("norm2_weight"); LOADP(L,n2w,SD,p); LN("norm2_bias"); LOADP(L,n2b,SD,p);
        #undef LN
    }
    LOAD(m,out0_w,SD); LOAD(m,out0_b,SD);
    LOAD(m,out1_w,(size_t)8*SD); LOAD(m,out1_b,8);
    return 0;
}
static void layernorm(const float *x,const float *w,const float *b,float *y,int n){
    float mean=0; for(int i=0;i<n;i++) mean+=x[i]; mean/=n;
    float var=0; for(int i=0;i<n;i++){float d=x[i]-mean;var+=d*d;} var/=n;
    float inv=1.0f/sqrtf(var+1e-5f);
    for(int i=0;i<n;i++) y[i]=(x[i]-mean)*inv*w[i]+b[i];
}
static inline float gelu(float x){return 0.5f*x*(1.0f+erff(x*0.7071067811865475f));}

static void sh_forward(const StateHead *m,const float *feats,int playing,int since,int since_bc,float *out){
    static float x[SV+1][SD], y[SV+1][SD], qkv[SV+1][3*SD], att[SV+1][SD];
    memcpy(x[0], m->cls, SD*sizeof(float));
    float ln[DHID];
    for(int t=0;t<SV;t++){
        layernorm(feats+(size_t)t*DHID,m->inp0_w,m->inp0_b,ln,DHID);
        dec_linear(ln,m->inp1_w,m->inp1_b,x[t+1],DHID,SD);
    }
    const float *pf=m->flag+playing*SD, *ps=m->since+since*SD, *pb=m->since_bc+since_bc*SD;
    for(int t=0;t<SV+1;t++) for(int d=0;d<SD;d++)
        x[t][d]+=m->pos[t*SD+d]+pf[d]+ps[d]+pb[d];
    for(int l=0;l<2;l++){
        const SLayer *L=&m->L[l];
        for(int t=0;t<SV+1;t++) layernorm(x[t],L->n1w,L->n1b,y[t],SD);
        for(int t=0;t<SV+1;t++) dec_linear(y[t],L->iqw,L->iqb,qkv[t],SD,3*SD);
        for(int h=0;h<SH;h++){
            float sc[SV+1][SV+1];
            for(int i=0;i<SV+1;i++){
                float mx=-1e30f;
                for(int j=0;j<SV+1;j++){
                    float s=0; for(int d=0;d<SK;d++)
                        s+=qkv[i][h*SK+d]*qkv[j][SD+h*SK+d];
                    s*=1.0f/sqrtf((float)SK); sc[i][j]=s; if(s>mx)mx=s;
                }
                float sum=0;
                for(int j=0;j<SV+1;j++){sc[i][j]=expf(sc[i][j]-mx);sum+=sc[i][j];}
                for(int j=0;j<SV+1;j++) sc[i][j]/=sum;
                for(int d=0;d<SK;d++){
                    float a=0; for(int j=0;j<SV+1;j++) a+=sc[i][j]*qkv[j][2*SD+h*SK+d];
                    att[i][h*SK+d]=a;
                }
            }
        }
        for(int t=0;t<SV+1;t++){
            float ao[SD],h1[SFF],h2[SD];
            dec_linear(att[t],L->ow,L->ob,ao,SD,SD);
            for(int d=0;d<SD;d++) x[t][d]+=ao[d];
            layernorm(x[t],L->n2w,L->n2b,y[t],SD);
            dec_linear(y[t],L->l1w,L->l1b,h1,SD,SFF);
            for(int i=0;i<SFF;i++) h1[i]=gelu(h1[i]);
            dec_linear(h1,L->l2w,L->l2b,h2,SFF,SD);
            for(int d=0;d<SD;d++) x[t][d]+=h2[d];
        }
    }
    float ln2[SD]; layernorm(x[0],m->out0_w,m->out0_b,ln2,SD);
    dec_linear(ln2,m->out1_w,m->out1_b,out,SD,8);
}

#ifdef E76_STANDALONE
int main(int argc,char**argv){
    if(argc<3){printf("usage: %s <state_weights> <audio_embed.bin> [state_out.bin]\n",argv[0]);return 1;}
    StateHead sh; if(sh_load(&sh,argv[1]))return 1;
    float *feats=(float*)malloc((size_t)SV*DHID*sizeof(float));
    FILE *f=fopen(argv[2],"rb"); if(!f){printf("missing audio embed\n");return 1;}
    if(fread(feats,sizeof(float),(size_t)SV*DHID,f)!=(size_t)SV*DHID){printf("short audio embed\n");return 1;}
    fclose(f);
    int playing=0, since=0, since_bc=0;
    float out[8]; sh_forward(&sh,feats,playing,since,since_bc,out);
    float pr[6], mx=-1e30f,sum=0;
    for(int i=0;i<6;i++) if(out[i]>mx)mx=out[i];
    for(int i=0;i<6;i++){pr[i]=expf(out[i]-mx);sum+=pr[i];}
    for(int i=0;i<6;i++) pr[i]/=sum;
    float bc=1.0f/(1.0f+expf(-out[6])), en=1.0f/(1.0f+expf(-out[7]));
    printf("E76 STATE probs6=%.4f,%.4f,%.4f,%.4f,%.4f,%.4f backchannel=%.4f english=%.4f\n",
           pr[0],pr[1],pr[2],pr[3],pr[4],pr[5],bc,en);
    if(argc>3){
        float st[10]; for(int i=0;i<6;i++)st[i]=pr[i]; st[6]=bc; st[7]=en; st[8]=4.0f; st[9]=3.0f;
        f=fopen(argv[3],"wb"); if(f){fwrite(st,sizeof(float),10,f);fclose(f);}
    }
    return 0;
}
#endif
