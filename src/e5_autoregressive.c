// E5.3: full M=1 autoregressive generation on DAYU210 (custom W8A8 runtime).
// Usage: e5_autoregressive <dir> [num_tokens] [core0:0|1] [start_token]
// <dir>: 96 M=1 layer subgraphs, 32 M=1 LM Head shards, embed_fp16.bin,
//        CPU-op weights Lxx_w_*.bin and w_final_norm.bin (from e4b-runtime).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <arm_neon.h>
#include "rknn_api.h"
#include "e73_decision.h"

#define NL 24
#define H 16
#define D 128
#define QKV 6144
#define HID 2048
#define FFN 6144
#define HQ 8
#define HKV 2
#define HD 256
#define ROT 64
#define QDIM 4096
#define KVDIM 512
#define VOCAB 248320
#define LMS 32
#define VCHUNK (VOCAB / LMS)
#define MAXSEQ 1024
#define EPS 1e-6f
#define LT 1.4426950408889634f

static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static int core0 = 1;
static int g_diag = 0;
#define DD(tag, ptr, n) do { if(g_diag) { char q[640]; snprintf(q,sizeof(q),"/data/local/tmp/rkllm-npu/%s.bin",tag); FILE *fp=fopen(q,"wb"); if(fp){fwrite(ptr,sizeof(float),n,fp);fclose(fp);} } } while(0)

static float half2f(unsigned short h) {
    unsigned int s=(h&0x8000u)<<16, e=(h>>10)&0x1fu, m=h&0x3ffu, o;
    if(e==0){ if(!m) o=s; else {float x=ldexpf((float)m,-24); if(s)x=-x; return x;} }
    else if(e==31) o=s|0x7f800000u|(m<<13);
    else o=s|((e+112)<<23)|(m<<13);
    float r; memcpy(&r,&o,4); return r;
}
static float qnt_scale(const rknn_tensor_attr *a){
    if(a->qnt_type==RKNN_TENSOR_QNT_DFP) return ldexpf(1.0f,-a->fl);
    if(a->qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && a->scale>0) return a->scale;
    return 1.0f/64.0f;
}
static inline float fast_exp(float x){return exp2f(x*LT);}
static inline float32x4_t vexp2_f(float32x4_t x){
    float v[4]; vst1q_f32(v,x);
    for(int i=0;i<4;i++) v[i]=exp2f(v[i]);
    return vld1q_f32(v);
}
static inline float32x4_t vsigmoid_fast(float32x4_t x){
    return vdupq_n_f32(1.0f)/(vdupq_n_f32(1.0f)+vexp2_f(vmulq_f32(vnegq_f32(x),vdupq_n_f32(LT))));
}
static inline float32x4_t vsilu_fast(float32x4_t x){return vmulq_f32(x,vsigmoid_fast(x));}

static float *load_f32(const char *dir,const char *name,size_t n){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing %s\n",p);exit(1);}
    float *a=(float*)malloc(n*sizeof(float));
    if(fread(a,sizeof(float),n,f)!=n){printf("short read %s\n",p);exit(1);}
    fclose(f); return a;
}
static int read_f32(const char *dir,const char *name,float *dst,size_t n){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing %s\n",p);return 1;}
    if(fread(dst,sizeof(float),n,f)!=n){printf("short read %s\n",p);fclose(f);return 1;}
    fclose(f); return 0;
}
static void write_f32(const char *dir,const char *name,const float *src,size_t n){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"wb"); if(f){fwrite(src,sizeof(float),n,f);fclose(f);}
}
static int read_i32(const char *dir,const char *name,int *v){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing %s\n",p);return 1;}
    if(fread(v,sizeof(int),1,f)!=1){fclose(f);return 1;}
    fclose(f); return 0;
}
static void write_i32(const char *dir,const char *name,int v){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"wb"); if(f){fwrite(&v,sizeof(int),1,f);fclose(f);}
}
static void rmsnorm(const float *x,const float *w,float *o,int cols){
    float var=0; for(int c=0;c<cols;c++) var+=x[c]*x[c];
    float inv=1.0f/sqrtf(var/cols+EPS);
    for(int c=0;c<cols;c++) o[c]=x[c]*inv*(1.0f+w[c]);
}

typedef struct { rknn_context ctx; rknn_tensor_mem *imem,*omem[4]; rknn_tensor_attr ia,oa[4];
                 int n_out; size_t in_bytes; float isc,osc[4]; int izp,ozp[4]; } RK;
static int rk_load(RK *r,const char *path){
    memset(r,0,sizeof(*r));
    if(rknn_init(&r->ctx,(void*)path,0,0,NULL)<0){printf("init FAIL %s\n",path);return 1;}
    rknn_set_core_mask(r->ctx,core0?RKNN_NPU_CORE_0:RKNN_NPU_CORE_0_1_2);
    memset(&r->ia,0,sizeof(r->ia)); r->ia.index=0;
    rknn_query(r->ctx,RKNN_QUERY_INPUT_ATTR,&r->ia,sizeof(r->ia));
    size_t in_e=1; for(uint32_t i=0;i<r->ia.n_dims;i++) in_e*=r->ia.dims[i];
    r->in_bytes=in_e*(r->ia.type==RKNN_TENSOR_INT8?1:(r->ia.type==RKNN_TENSOR_FLOAT16?2:4));
    r->isc=qnt_scale(&r->ia); r->izp=(r->ia.qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->ia.zp:0;
    r->imem=rknn_create_mem(r->ctx,r->in_bytes);
    if(!r->imem){printf("E94 IMEM FAIL %s\n",path);return 1;}
    rknn_set_io_mem(r->ctx,r->imem,&r->ia);
    rknn_input_output_num io; memset(&io,0,sizeof(io));
    rknn_query(r->ctx,RKNN_QUERY_IN_OUT_NUM,&io,sizeof(io));
    r->n_out=io.n_output>4?4:io.n_output;
    for(int i=0;i<r->n_out;i++){
        memset(&r->oa[i],0,sizeof(r->oa[i])); r->oa[i].index=i;
        rknn_query(r->ctx,RKNN_QUERY_OUTPUT_ATTR,&r->oa[i],sizeof(r->oa[i]));
        size_t oe=1; for(uint32_t d=0;d<r->oa[i].n_dims;d++) oe*=r->oa[i].dims[d];
        size_t esz=(r->oa[i].type==RKNN_TENSOR_INT8)?1:(r->oa[i].type==RKNN_TENSOR_FLOAT16?2:4);
        r->omem[i]=rknn_create_mem(r->ctx,oe*esz);
        if(!r->omem[i]){printf("E94 OMEM FAIL %s out%d\n",path,i);return 1;}
        rknn_set_io_mem(r->ctx,r->omem[i],&r->oa[i]);
        r->osc[i]=qnt_scale(&r->oa[i]);
        r->ozp[i]=(r->oa[i].qnt_type==RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC)?r->oa[i].zp:0;
    }
    return 0;
}
static void rk_run(RK *r,const float *in){
    if(r->ia.type==RKNN_TENSOR_INT8){
        signed char *p=(signed char*)r->imem->virt_addr;
        float inv=1.0f/r->isc, zp=(float)r->izp;
        for(size_t i=0;i<r->in_bytes;i++){
            float v=in[i]*inv+zp;
            p[i]=(signed char)(v>127?127:v<-128?-128:(int)(v>=0?v+0.5f:v-0.5f));
        }
    } else memcpy(r->imem->virt_addr,in,r->in_bytes);
    rknn_run(r->ctx,NULL);
}
static void rk_out_f32(RK *r,int o,float *dst,size_t n){
    if(r->oa[o].type==RKNN_TENSOR_INT8){
        signed char *p=(signed char*)r->omem[o]->virt_addr;
        float sc=r->osc[o]; int zp=r->ozp[o];
        for(size_t i=0;i<n;i++) dst[i]=(float)(p[i]-zp)*sc;
    } else memcpy(dst,r->omem[o]->virt_addr,n*sizeof(float));
}

typedef struct {
    RK qkv,o,mu,md;
    float *w_in,*w_post,*w_gdn_norm,*w_Alog,*w_dtb,*w_conv,*w_qnorm,*w_knorm;
    int full;
} Layer;

// Exact M=1 GDN recurrent delta rule (T=1 limit of chunk_gated_delta_rule):
//   v_pred = exp(g) * (k^T S);  v_new = beta*(v - v_pred);
//   S_new  = exp(g)*S + k (x) v_new;  core = q^T S_new
static void gdn_step(const float *qkv,const float *z,const float *b,const float *a,
                     const float *wc,const float *Alog,const float *dtb,const float *nw,
                     float *conv_hist,float *S,float *core){
    float mqkv[QKV];
    static float32x4_t W[QKV];
    for(int c4=0;c4<QKV/4;c4++) for(int k=0;k<4;k++){
        float v[4]={wc[(c4*4+0)*4+k], wc[(c4*4+1)*4+k],
                    wc[(c4*4+2)*4+k], wc[(c4*4+3)*4+k]};
        W[c4*4+k]=vld1q_f32(v);
    }
    for(int c4=0;c4<QKV/4;c4++){
        int c=c4*4;
        float32x4_t s=vmulq_f32(W[c4*4+3],vld1q_f32(qkv+c));
        s=vfmaq_f32(s,W[c4*4+2],vld1q_f32(conv_hist+2*QKV+c));
        s=vfmaq_f32(s,W[c4*4+1],vld1q_f32(conv_hist+QKV+c));
        s=vfmaq_f32(s,W[c4*4+0],vld1q_f32(conv_hist+c));
        vst1q_f32(mqkv+c,vsilu_fast(s));
    }
    DD("e6d_mqkv",mqkv,QKV);
    memmove(conv_hist,conv_hist+QKV,2*QKV*sizeof(float));
    memcpy(conv_hist+2*QKV,qkv,QKV*sizeof(float));
    for(int h=0;h<H;h++){
        const float *q0=mqkv+h*D, *k0=mqkv+D*H+h*D, *v0=mqkv+2*D*H+h*D;
        float sq=0,sk=0;
        for(int d=0;d<D;d++){sq+=q0[d]*q0[d];sk+=k0[d]*k0[d];}
        float rq=(1.0f/sqrtf(D))/sqrtf(sq+EPS), rk=1.0f/sqrtf(sk+EPS);
        if(g_diag && h==0){
            float qk=0,vn2=0; for(int d=0;d<D;d++){ qk+=(q0[d]*rq)*(k0[d]*rk); vn2+=v0[d]*v0[d]; }
            printf("DIAG h0 sq=%.5f sk=%.5f rq=%.5f rk=%.5f qk=%.5f vnorm=%.5f\n",
                   sq,sk,rq,rk,qk,sqrtf(vn2)); fflush(stdout);
        }
        float q[D],k[D];
        float32x4_t vrq=vdupq_n_f32(rq), vrk=vdupq_n_f32(rk);
        for(int d=0;d<D;d+=4){
            vst1q_f32(q+d,vmulq_f32(vld1q_f32(q0+d),vrq));
            vst1q_f32(k+d,vmulq_f32(vld1q_f32(k0+d),vrk));
        }
        float beta=1.0f/(1.0f+fast_exp(-b[h]));
        float x=a[h]+dtb[h];
        float sp=x>20.0f?x:log1pf(fast_exp(x));
        float ed=fast_exp(-expf(Alog[h])*sp);
        float *Sh=S+h*D*D;
        // Exact M=1 state recurrence; scalar FP32 matches PyTorch chunk reference.
        float vpred_s[D];
        for(int d=0;d<D;d++) vpred_s[d]=0.0f;
        for(int aa=0;aa<D;aa++){
            float kv=ed*k[aa];
            float *Sa=Sh+aa*D;
            for(int d=0;d<D;d++) vpred_s[d]+=kv*Sa[d];
        }
        for(int d=0;d<D;d++) core[h*D+d]=0.0f;
        for(int aa=0;aa<D;aa++){
            float ka=beta*k[aa], qa=q[aa];
            float *Sa=Sh+aa*D;
            for(int d=0;d<D;d++){
                float vn=v0[d]-vpred_s[d];
                float nrow=ed*Sa[d]+ka*vn;
                Sa[d]=nrow;
                core[h*D+d]+=qa*nrow;
            }
        }
        if(g_diag){
            float cn=0, rc=0, dt=0, refc[D];
            for(int d=0;d<D;d++){ cn+=core[h*D+d]*core[h*D+d]; refc[d]=0; }
            for(int aa=0;aa<D;aa++){
                float coeff=beta*k[aa];
                for(int d=0;d<D;d++) refc[d]+=q[aa]*coeff*v0[d];
            }
            for(int d=0;d<D;d++){ rc+=refc[d]*refc[d]; dt+=core[h*D+d]*refc[d]; }
            printf("DIAG h=%2d neon=%.6f scalar=%.6f cos=%.5f beta=%.5f ed=%.5f\n",
                   h,sqrtf(cn),sqrtf(rc),dt/(sqrtf(cn)*sqrtf(rc)+1e-30f),beta,ed);
            if(h==0){ DD("e6d_q_h0",q,D); DD("e6d_k_h0",k,D); DD("e6d_v_h0",v0,D); DD("e6d_core_h0",core,D); }
            fflush(stdout);
        }
        float var=0; for(int d=0;d<D;d++) var+=core[h*D+d]*core[h*D+d];
        float32x4_t r=vdupq_n_f32(1.0f/sqrtf(var/D+EPS));
        for(int d=0;d<D;d+=4){
            float32x4_t c=vld1q_f32(core+h*D+d), nwv=vld1q_f32(nw+d);
            vst1q_f32(core+h*D+d,vmulq_f32(nwv,vmulq_f32(vmulq_f32(c,r),
                      vsilu_fast(vld1q_f32(z+h*D+d)))));
        }
        if(g_diag && h==0){
            float cn=0,zmax=0,zmin=0;
            for(int d=0;d<D;d++){ cn+=core[d]*core[d]; if(z[d]>zmax)zmax=z[d]; if(z[d]<zmin)zmin=z[d]; }
            printf("DIAG h0 normed_norm=%.6f core0=%.6f,%.6f,%.6f zmax=%.4f zmin=%.4f\n",
                   sqrtf(cn),core[0],core[1],core[2],zmax,zmin); fflush(stdout);
        }
    }
}

// M=1 full attention with incremental KV cache + RoPE + output gate
static void full_step(const float *qp,const float *kp,const float *vp,
                      const float *wq,const float *wk,const float *cs,const float *sn,
                      float *ao,float *kc,float *vc,int pos){
    float q[HQ][HD],k[HKV][HD];
    for(int h=0;h<HQ;h++){
        const float *s=qp+h*(HD*2);
        float var=0; for(int d=0;d<HD;d++) var+=s[d]*s[d];
        float inv=1.0f/sqrtf(var/HD+EPS);
        for(int d=0;d<HD;d++) q[h][d]=s[d]*inv*(1.0f+wq[d]);
        for(int d=0;d<ROT/2;d++){
            float a=q[h][d],b=q[h][d+ROT/2];
            q[h][d]=a*cs[d]-b*sn[d]; q[h][d+ROT/2]=b*cs[d+ROT/2]+a*sn[d+ROT/2];
        }
    }
    for(int h=0;h<HKV;h++){
        const float *s=kp+h*HD;
        float var=0; for(int d=0;d<HD;d++) var+=s[d]*s[d];
        float inv=1.0f/sqrtf(var/HD+EPS);
        for(int d=0;d<HD;d++) k[h][d]=s[d]*inv*(1.0f+wk[d]);
        for(int d=0;d<ROT/2;d++){
            float a=k[h][d],b=k[h][d+ROT/2];
            k[h][d]=a*cs[d]-b*sn[d]; k[h][d+ROT/2]=b*cs[d+ROT/2]+a*sn[d+ROT/2];
        }
        memcpy(kc+((size_t)pos*HKV+h)*HD,k[h],HD*sizeof(float));
        memcpy(vc+((size_t)pos*HKV+h)*HD,vp+h*HD,HD*sizeof(float));
    }
    const float scale=1.0f/sqrtf((float)HD);
    float sc[MAXSEQ];
    for(int h=0;h<HQ;h++){
        int kh=h/(HQ/HKV);
        float mx=-1e30f;
        for(int j=0;j<=pos;j++){
            const float32x4_t *kj=(const float32x4_t*)(kc+((size_t)j*HKV+kh)*HD);
            float32x4_t acc=vdupq_n_f32(0.0f);
            for(int d=0;d<HD/4;d++) acc=vfmaq_f32(acc,((const float32x4_t*)q[h])[d],kj[d]);
            float s=vaddvq_f32(acc)*scale; sc[j]=s; if(s>mx)mx=s;
        }
        float sum=0;
        for(int j=0;j<=pos;j++){ sc[j]=fast_exp(sc[j]-mx); sum+=sc[j]; }
        float32x4_t *out=(float32x4_t*)(ao+h*HD);
        for(int d=0;d<HD/4;d++) out[d]=vdupq_n_f32(0.0f);
        for(int j=0;j<=pos;j++){
            float32x4_t pv=vdupq_n_f32(sc[j]/sum);
            const float32x4_t *vj=(const float32x4_t*)(vc+((size_t)j*HKV+kh)*HD);
            for(int d=0;d<HD/4;d++) out[d]=vfmaq_f32(out[d],pv,vj[d]);
        }
        const float *g=qp+h*(HD*2)+HD;
        for(int d=0;d<HD;d+=4)
            vst1q_f32(ao+h*HD+d,vmulq_f32(vld1q_f32(ao+h*HD+d),vsigmoid_fast(vld1q_f32(g+d))));
    }
}

#ifndef E10_NO_MAIN
int main(int argc,char **argv){
    if(argc<2){printf("usage: %s <dir> [num_tokens] [core0:0|1] [start_token]\n",argv[0]);return 1;}
    const char *dir=argv[1];
    int ntok=(argc>2)?atoi(argv[2]):16;
    core0=(argc>3)?atoi(argv[3]):1;
    int cur_tok=(argc>4)?atoi(argv[4]):100;
    char p[640],n[64];
    Layer L[NL]; memset(L,0,sizeof(L));
    float *gdn_state[NL], *conv_hist[NL], *kcache[6], *vcache[6];
    for(int i=0;i<NL;i++){
        snprintf(n,sizeof(n),"L%02d_",i);
        L[i].full=(i%4==3);
        snprintf(n,sizeof(n),"L%02d_w_in_ln",i);  L[i].w_in=load_f32(dir,n,HID);
        snprintf(n,sizeof(n),"L%02d_w_post_ln",i); L[i].w_post=load_f32(dir,n,HID);
        if(L[i].full){
            snprintf(n,sizeof(n),"L%02d_w_q_norm",i); L[i].w_qnorm=load_f32(dir,n,HD);
            snprintf(n,sizeof(n),"L%02d_w_k_norm",i); L[i].w_knorm=load_f32(dir,n,HD);
            kcache[i/4]=(float*)calloc((size_t)MAXSEQ*HKV*HD,sizeof(float));
            vcache[i/4]=(float*)calloc((size_t)MAXSEQ*HKV*HD,sizeof(float));
        } else {
            snprintf(n,sizeof(n),"L%02d_w_gdn_norm",i); L[i].w_gdn_norm=load_f32(dir,n,D);
            snprintf(n,sizeof(n),"L%02d_w_A_log",i);    L[i].w_Alog=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"L%02d_w_dt_bias",i);  L[i].w_dtb=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"L%02d_w_conv1d",i);   L[i].w_conv=load_f32(dir,n,QKV*4);
            gdn_state[i]=(float*)calloc((size_t)H*D*D,sizeof(float));
            conv_hist[i]=(float*)calloc(3*QKV,sizeof(float));
        }
        snprintf(n,sizeof(n),"L%02d_qkv",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&L[i].qkv,p))return 1;
        snprintf(n,sizeof(n),"L%02d_o",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&L[i].o,p))return 1;
        snprintf(n,sizeof(n),"L%02d_mlp_up",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&L[i].mu,p))return 1;
        snprintf(n,sizeof(n),"L%02d_mlp_down",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&L[i].md,p))return 1;
        if((i+1)%6==0){printf("LOADED %d/24 layers\n",i+1);fflush(stdout);}
    }
    RK lm[LMS]; memset(lm,0,sizeof(lm));
    const int no_lm = (getenv("E9_NO_LMHEAD") != NULL);
    if(!no_lm){
        for(int k=0;k<LMS;k++){snprintf(p,sizeof(p),"%s/lm_head_n32_s%d_w8a8.rknn",dir,k);if(rk_load(&lm[k],p))return 1;}
        printf("LOADED LM HEAD 32 shards\n"); fflush(stdout);
    }
    float w_final[HID];
    snprintf(p,sizeof(p),"%s/w_final_norm.bin",dir);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing w_final_norm\n");return 1;}
    fread(w_final,sizeof(float),HID,f); fclose(f);
    snprintf(p,sizeof(p),"%s/embed_fp16.bin",dir);
    int efd=open(p,O_RDONLY); if(efd<0){printf("missing embed_fp16.bin\n");return 1;}
    size_t esz=(size_t)VOCAB*HID*sizeof(unsigned short);
    unsigned short *embed=(unsigned short*)mmap(NULL,esz,PROT_READ,MAP_PRIVATE,efd,0);
    if(embed==MAP_FAILED){printf("embed mmap FAIL size=%zu\n",esz);return 1;}
    close(efd);
    printf("MMAP embed %.1f MB\n",esz/1e6); fflush(stdout);
    float inv_freq[ROT/2];
    for(int i=0;i<ROT/2;i++) inv_freq[i]=1.0f/powf(1e7f,(float)(2*i)/(float)ROT);
    float *x=(float*)malloc(HID*sizeof(float)), *h=(float*)malloc(HID*sizeof(float));
    float *x1=(float*)malloc(HID*sizeof(float)), *h2=(float*)malloc(HID*sizeof(float));
    float *act=(float*)malloc(FFN*sizeof(float)), *ao=(float*)malloc(HID*sizeof(float));
    // E6: intermediate hidden-state capture (decision [8,10,12] + talker [0,16,23])
    const int e6_layers[6] = {0, 8, 10, 12, 16, 23};
    int e6_on = (getenv("E6_DUMP") != NULL) || (getenv("E7_HIDDEN_HOST") != NULL) ||
                (getenv("E9_FEAT_OUT") != NULL);
    const char *e6_path = getenv("E6_DUMP_FILE");
    FILE *ef = e6_path ? fopen(e6_path, "wb") : NULL;
    float (*e6_feat)[6][HID] = e6_on ? (float (*)[6][HID])calloc(ntok, sizeof(*e6_feat)) : NULL;
    int pos=0;
    const char *e7_load = getenv("E7_STATE_LOAD");
    if(e7_load){
        if(read_i32(e7_load,"state_pos",&pos))return 1;
        for(int i=0;i<NL;i++){
            snprintf(n,sizeof(n),"L%02d",i);
            if(L[i].full){
                int kl=0; char k[96],v[96],l[96];
                snprintf(k,sizeof(k),"k_cache_%s",n);
                snprintf(v,sizeof(v),"v_cache_%s",n);
                snprintf(l,sizeof(l),"kv_len_%s",n);
                if(read_i32(e7_load,l,&kl))return 1;
                if(kl>MAXSEQ){printf("bad kv_len %d\n",kl);return 1;}
                if(read_f32(e7_load,k,kcache[i/4],(size_t)kl*HKV*HD))return 1;
                if(read_f32(e7_load,v,vcache[i/4],(size_t)kl*HKV*HD))return 1;
            } else {
                char g[96],c[96];
                snprintf(g,sizeof(g),"gdn_state_%s",n);
                snprintf(c,sizeof(c),"conv_hist_%s",n);
                if(read_f32(e7_load,g,gdn_state[i],(size_t)H*D*D))return 1;
                if(read_f32(e7_load,c,conv_hist[i],(size_t)3*QKV))return 1;
            }
        }
        printf("E7 STATE LOADED pos=%d dir=%s\n",pos,e7_load);fflush(stdout);
    }
    const int e7_fixed = (getenv("E7_FIXED_TOKENS") != NULL);
    int *e9_tokens = NULL;
    const char *tf = getenv("E9_TOKENS_FILE");
    if(tf){
        FILE *tfp=fopen(tf,"rb");
        if(!tfp){printf("E9 TOKENS OPEN FAIL %s\n",tf);return 1;}
        e9_tokens=(int*)calloc(ntok,sizeof(int));
        if(fread(e9_tokens,sizeof(int),ntok,tfp)!=(size_t)ntok){
            printf("E9 TOKENS SHORT %s\n",tf);return 1;
        }
        fclose(tfp);
        printf("E9 TOKENS LOADED %s n=%d first=%d\n",tf,ntok,e9_tokens[0]);fflush(stdout);
    }
    const int e7_early = (getenv("E7_EARLY_EXIT") != NULL);
    Dec dec; float (*dec_hist)[DL][DHID] = NULL;
    if(e7_early){
        const char *dd = getenv("E7_DEC_DIR"); if(!dd) dd = "./decision";
        if(dec_load(&dec, dd)){ printf("E7 DEC LOAD FAIL %s\n",dd); return 1; }
        dec_hist = (float (*)[DL][DHID])calloc((size_t)DT*DL*DHID,sizeof(float));
        printf("E7 DECISION LOADED dir=%s\n",dd); fflush(stdout);
    }
    float dec_state[10] = {0.15f,0.25f,0.10f,0.05f,0.20f,0.15f,0.10f,0.05f,4.0f,3.0f};
    const char *stf = getenv("E7_DEC_STATE_FILE");
    if(stf){
        FILE *sf=fopen(stf,"rb");
        if(!sf || fread(dec_state,sizeof(float),10,sf)!=10){printf("E7 DEC STATE FAIL %s\n",stf);return 1;}
        fclose(sf);
        printf("E7 DEC STATE LOADED %s\n",stf);fflush(stdout);
    }
    const int force_listen = (getenv("E7_DEC_FORCE_LISTEN") != NULL);
    const int dec_playback = (getenv("E7_DEC_PLAYBACK") && atoi(getenv("E7_DEC_PLAYBACK")) != 0);
    int hid_fd = -1;
    const char *hh = getenv("E7_HIDDEN_HOST"), *hport = getenv("E7_HIDDEN_PORT");
    if(hh && hport){
        hid_fd = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in sa; memset(&sa,0,sizeof(sa));
        sa.sin_family=AF_INET; sa.sin_port=htons(atoi(hport));
        inet_pton(AF_INET, hh, &sa.sin_addr);
        if(hid_fd<0 || connect(hid_fd,(struct sockaddr*)&sa,sizeof(sa))<0){
            printf("E7 HIDDEN CONNECT FAIL %s:%s\n",hh,hport); hid_fd=-1;
        } else { printf("E7 HIDDEN STREAM %s:%s\n",hh,hport); fflush(stdout); }
    }
    printf("E5.3 AUTOREGRESSIVE START ntok=%d core0=%d start=%d pos=%d\n",ntok,core0,cur_tok,pos);fflush(stdout);
    for(int step=0;step<ntok;step++){
        double t0=now_ms();
        int skip_lm=0, slot=step%DT;
        if(e7_fixed) cur_tok=100+step;
        if(e9_tokens) cur_tok=e9_tokens[step];
        const unsigned short *er=embed+(size_t)cur_tok*HID;
        for(int d=0;d<HID;d++) x[d]=half2f(er[d]);
        float cs[ROT],sn[ROT];
        for(int d=0;d<ROT;d++){float v=(float)pos*inv_freq[d%(ROT/2)];cs[d]=cosf(v);sn[d]=sinf(v);}
        for(int i=0;i<NL;i++){
            g_diag = (step==0 && i==0 && getenv("E6_DIAG") != NULL);
            DD("e6d_x0",x,HID);
            if(step==0 && getenv("AR_TRACE")){printf("L%02d qkv\n",i);fflush(stdout);}
            rmsnorm(x,L[i].w_in,h,HID); DD("e6d_h0",h,HID); rk_run(&L[i].qkv,h);
            if(L[i].full){
                float qp[QDIM],kp[KVDIM],vp[KVDIM];
                rk_out_f32(&L[i].qkv,0,qp,QDIM);
                rk_out_f32(&L[i].qkv,1,kp,KVDIM);
                rk_out_f32(&L[i].qkv,2,vp,KVDIM);
                full_step(qp,kp,vp,L[i].w_qnorm,L[i].w_knorm,cs,sn,ao,
                          kcache[i/4],vcache[i/4],pos);
            } else {
                float a16[16],b16[16],qkv_f[QKV],z[HID];
                rk_out_f32(&L[i].qkv,0,a16,16);
                rk_out_f32(&L[i].qkv,1,b16,16);
                rk_out_f32(&L[i].qkv,2,qkv_f,QKV);
                rk_out_f32(&L[i].qkv,3,z,HID);
                DD("e6d_a16",a16,16); DD("e6d_b16",b16,16);
                DD("e6d_qkv",qkv_f,QKV); DD("e6d_z",z,HID);
                gdn_step(qkv_f,z,b16,a16,L[i].w_conv,L[i].w_Alog,L[i].w_dtb,
                         L[i].w_gdn_norm,conv_hist[i],gdn_state[i],ao);
            }
            if(step==0 && getenv("AR_TRACE")){printf("L%02d o\n",i);fflush(stdout);}
            rk_run(&L[i].o,ao);
            float o_f[HID]; rk_out_f32(&L[i].o,0,o_f,HID);
            DD("e6d_ao",ao,HID); DD("e6d_of",o_f,HID);
            for(int d=0;d<HID;d++) x1[d]=x[d]+o_f[d];
            DD("e6d_x1",x1,HID);
            if(step==0 && getenv("AR_TRACE")){printf("L%02d mu\n",i);fflush(stdout);}
            rmsnorm(x1,L[i].w_post,h2,HID); rk_run(&L[i].mu,h2);
            float g[FFN],u[FFN];
            rk_out_f32(&L[i].mu,0,g,FFN); rk_out_f32(&L[i].mu,1,u,FFN);
            for(int j=0;j<FFN;j+=4)
                vst1q_f32(act+j,vmulq_f32(vsilu_fast(vld1q_f32(g+j)),vld1q_f32(u+j)));
            if(step==0 && getenv("AR_TRACE")){printf("L%02d md\n",i);fflush(stdout);}
            rk_run(&L[i].md,act);
            float d_f[HID]; rk_out_f32(&L[i].md,0,d_f,HID);
            for(int d=0;d<HID;d++) x[d]=x1[d]+d_f[d];
            if(e6_on){
                for(int s=0;s<6;s++) if(i==e6_layers[s]){
                    memcpy(e6_feat[step][s], x, HID*sizeof(float));
                    break;
                }
            }
            if(e7_early && (i==8 || i==10 || i==12)){
                int dl = (i==8)?0:((i==10)?1:2);
                memcpy(dec_hist[slot][dl], x, DHID*sizeof(float));
            }
            if(e7_early && i==12){
                float hidden[DT][DL][DHID], pr[3];
                memcpy(hidden[0], dec_hist[slot],            (size_t)DL*DHID*sizeof(float));
                memcpy(hidden[1], dec_hist[(slot+2)%DT],    (size_t)DL*DHID*sizeof(float));
                memcpy(hidden[2], dec_hist[(slot+1)%DT],    (size_t)DL*DHID*sizeof(float));
                dec_run(&dec, (const float *)hidden, dec_state, dec_playback, pr);
                int act = (pr[0]>=pr[1] && pr[0]>=pr[2]) ? 0 : ((pr[1]>=pr[2]) ? 1 : 2);
                const char *an[3] = {"answer","listen","ignore"};
                printf("E7_DEC step=%2d t=%.1fms probs=%.4f,%.4f,%.4f action=%s\n",
                       step, now_ms()-t0, pr[0],pr[1],pr[2], an[act]); fflush(stdout);
                skip_lm = (act == 1) || force_listen;
            }
        }
        int best=-1;
        if(skip_lm || e9_tokens || no_lm){
            best = (100 + step + 1) % VOCAB;
        } else {
        rmsnorm(x,w_final,h,HID);
        best=0; float bv=-1e30f;
        for(int k=0;k<LMS;k++){
            rk_run(&lm[k],h);
            signed char *o=(signed char*)lm[k].omem[0]->virt_addr;
            float sc=lm[k].osc[0]; int zp=lm[k].ozp[0];
            for(int v=0;v<VCHUNK;v++){
                float val=(float)(o[v]-zp)*sc;
                if(val>bv){bv=val;best=k*VCHUNK+v;}
            }
        }
        }
        if(e6_on){
            for(int s=0;s<6;s++){
                double sum=0,n2=0;
                for(int d=0;d<HID;d++){ float v=e6_feat[step][s][d]; sum+=v; n2+=(double)v*v; }
                printf("E6_FEAT step=%d layer=%2d sum=%.4f norm=%.4f\n",step,e6_layers[s],sum,sqrt(n2));
                if(ef) fwrite(e6_feat[step][s],sizeof(float),HID,ef);
            }
            fflush(stdout);
        }
        printf("STEP %2d pos=%2d in=%d -> next=%d  %.1f ms\n",step,pos,cur_tok,best,now_ms()-t0);
        fflush(stdout);
        if(hid_fd>=0){
            size_t hb=(size_t)6*HID*sizeof(float);
            char hdr[64]; int hn=snprintf(hdr,sizeof(hdr),"HIDDEN %zu\n",hb);
            if(write(hid_fd,hdr,hn)!=hn || write(hid_fd,e6_feat[step],hb)!=(ssize_t)hb){
                printf("E7 HIDDEN SEND FAIL\n"); close(hid_fd); hid_fd=-1;
            }
        }
        cur_tok=best; pos++;
    }
    const char *e7_save = getenv("E7_STATE_SAVE");
    if(e7_save){
        write_i32(e7_save,"state_pos",pos);
        for(int i=0;i<NL;i++){
            snprintf(n,sizeof(n),"L%02d",i);
            if(L[i].full){
                char k[96],v[96],l[96];
                snprintf(k,sizeof(k),"k_cache_%s",n);
                snprintf(v,sizeof(v),"v_cache_%s",n);
                snprintf(l,sizeof(l),"kv_len_%s",n);
                write_f32(e7_save,k,kcache[i/4],(size_t)pos*HKV*HD);
                write_f32(e7_save,v,vcache[i/4],(size_t)pos*HKV*HD);
                write_i32(e7_save,l,pos);
            } else {
                char g[96],c[96];
                snprintf(g,sizeof(g),"gdn_state_%s",n);
                snprintf(c,sizeof(c),"conv_hist_%s",n);
                write_f32(e7_save,g,gdn_state[i],(size_t)H*D*D);
                write_f32(e7_save,c,conv_hist[i],(size_t)3*QKV);
            }
        }
        printf("E7 STATE SAVED pos=%d dir=%s\n",pos,e7_save);
    }
    const char *fo = getenv("E9_FEAT_OUT");
    if(fo && e6_feat && ntok>0){
        float feat6144[3*HID];
        memcpy(feat6144,      e6_feat[ntok-1][0], HID*sizeof(float)); // layer 0
        memcpy(feat6144+HID,  e6_feat[ntok-1][4], HID*sizeof(float)); // layer 16
        memcpy(feat6144+2*HID,e6_feat[ntok-1][5], HID*sizeof(float)); // layer 23
        FILE *fp=fopen(fo,"wb");
        if(fp){fwrite(feat6144,sizeof(float),3*HID,fp);fclose(fp);
               printf("E9 FEAT OUT %s (6144 floats from layers 0,16,23)\n",fo);fflush(stdout);}
    }
    if(ef) fclose(ef);
    return 0;
}
#endif /* E10_NO_MAIN */

/* ============================================================================
 * E10 library API: persistent Thinker state, step-by-step streaming generation.
 * Built with -DE10_LIB -DE10_NO_MAIN and linked into e10_resident.
 * ============================================================================ */
#ifdef E10_LIB
typedef struct {
    Layer L[NL];
    float *gdn_state[NL], *conv_hist[NL], *kcache[6], *vcache[6];
    RK lm[LMS];
    float w_final[HID], inv_freq[ROT/2];
    unsigned short *embed;
    float *x, *h, *x1, *h2, *act, *ao;
    int pos, has_lm;
} ThinkerSt;
static ThinkerSt TK;

int e5_init(const char *dir, int use_core012){
    memset(&TK,0,sizeof(TK));
    core0 = use_core012 ? 0 : 1;
    char p[640], n[64];
    for(int i=0;i<NL;i++){
        snprintf(n,sizeof(n),"L%02d_",i);
        TK.L[i].full=(i%4==3);
        snprintf(n,sizeof(n),"L%02d_w_in_ln",i);  TK.L[i].w_in=load_f32(dir,n,HID);
        snprintf(n,sizeof(n),"L%02d_w_post_ln",i); TK.L[i].w_post=load_f32(dir,n,HID);
        if(TK.L[i].full){
            snprintf(n,sizeof(n),"L%02d_w_q_norm",i); TK.L[i].w_qnorm=load_f32(dir,n,HD);
            snprintf(n,sizeof(n),"L%02d_w_k_norm",i); TK.L[i].w_knorm=load_f32(dir,n,HD);
            TK.kcache[i/4]=(float*)calloc((size_t)MAXSEQ*HKV*HD,sizeof(float));
            TK.vcache[i/4]=(float*)calloc((size_t)MAXSEQ*HKV*HD,sizeof(float));
        }else{
            snprintf(n,sizeof(n),"L%02d_w_gdn_norm",i); TK.L[i].w_gdn_norm=load_f32(dir,n,D);
            snprintf(n,sizeof(n),"L%02d_w_A_log",i);    TK.L[i].w_Alog=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"L%02d_w_dt_bias",i);  TK.L[i].w_dtb=load_f32(dir,n,H);
            snprintf(n,sizeof(n),"L%02d_w_conv1d",i);   TK.L[i].w_conv=load_f32(dir,n,QKV*4);
            TK.gdn_state[i]=(float*)calloc((size_t)H*D*D,sizeof(float));
            TK.conv_hist[i]=(float*)calloc(3*QKV,sizeof(float));
        }
        snprintf(n,sizeof(n),"L%02d_qkv",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&TK.L[i].qkv,p))return 1;
        snprintf(n,sizeof(n),"L%02d_o",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&TK.L[i].o,p))return 1;
        snprintf(n,sizeof(n),"L%02d_mlp_up",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&TK.L[i].mu,p))return 1;
        snprintf(n,sizeof(n),"L%02d_mlp_down",i);
        snprintf(p,sizeof(p),"%s/%s_w8a8.rknn",dir,n); if(rk_load(&TK.L[i].md,p))return 1;
    }
    TK.has_lm = (getenv("E9_NO_LMHEAD") == NULL);
    if(TK.has_lm){
        for(int k=0;k<LMS;k++){
            snprintf(p,sizeof(p),"%s/lm_head_n32_s%d_w8a8.rknn",dir,k);
            if(rk_load(&TK.lm[k],p))return 1;
        }
    }
    snprintf(p,sizeof(p),"%s/w_final_norm.bin",dir);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing w_final_norm\n");return 1;}
    if(fread(TK.w_final,sizeof(float),HID,f)!=HID){fclose(f);return 1;} fclose(f);
    snprintf(p,sizeof(p),"%s/embed_fp16.bin",dir);
    int efd=open(p,O_RDONLY); if(efd<0){printf("missing embed_fp16.bin\n");return 1;}
    size_t esz=(size_t)VOCAB*HID*sizeof(unsigned short);
    TK.embed=(unsigned short*)mmap(NULL,esz,PROT_READ,MAP_PRIVATE,efd,0);
    if(TK.embed==MAP_FAILED){printf("embed mmap FAIL\n");return 1;} close(efd);
    for(int i=0;i<ROT/2;i++) TK.inv_freq[i]=1.0f/powf(1e7f,(float)(2*i)/(float)ROT);
    TK.x=(float*)malloc(HID*sizeof(float)); TK.h=(float*)malloc(HID*sizeof(float));
    TK.x1=(float*)malloc(HID*sizeof(float)); TK.h2=(float*)malloc(HID*sizeof(float));
    TK.act=(float*)malloc(FFN*sizeof(float)); TK.ao=(float*)malloc(HID*sizeof(float));
    TK.pos=0;
    printf("E10 THINKER READY core012=%d lm=%d\n",!core0,TK.has_lm); fflush(stdout);
    return 0;
}

const float *e5_get_embed(int tok){
    static float tmp[HID];
    const unsigned short *er=TK.embed+(size_t)tok*HID;
    for(int d=0;d<HID;d++) tmp[d]=half2f(er[d]);
    return tmp;
}

void e5_reset(void){
    TK.pos=0;
    for(int i=0;i<NL;i++){
        if(TK.L[i].full) memset(TK.kcache[i/4],0,(size_t)MAXSEQ*HKV*HD*sizeof(float)),
                         memset(TK.vcache[i/4],0,(size_t)MAXSEQ*HKV*HD*sizeof(float));
        else memset(TK.gdn_state[i],0,(size_t)H*D*D*sizeof(float)),
             memset(TK.conv_hist[i],0,3*QKV*sizeof(float));
    }
}

/* Load M=64/256 prefill state saved by e4b_model.c (E7.1 format). */
int e5_load_state(const char *dir){
    char n[64], p[640];
    if(read_i32(dir,"state_pos",&TK.pos))return 1;
    for(int i=0;i<NL;i++){
        snprintf(n,sizeof(n),"L%02d",i);
        if(TK.L[i].full){
            int kl=0; char k[96],v[96],l[96];
            snprintf(k,sizeof(k),"k_cache_%s",n);
            snprintf(v,sizeof(v),"v_cache_%s",n);
            snprintf(l,sizeof(l),"kv_len_%s",n);
            if(read_i32(dir,l,&kl))return 1;
            if(kl>MAXSEQ){printf("bad kv_len %d\n",kl);return 1;}
            if(read_f32(dir,k,TK.kcache[i/4],(size_t)kl*HKV*HD))return 1;
            if(read_f32(dir,v,TK.vcache[i/4],(size_t)kl*HKV*HD))return 1;
        }else{
            char g[96],c[96];
            snprintf(g,sizeof(g),"gdn_state_%s",n);
            snprintf(c,sizeof(c),"conv_hist_%s",n);
            if(read_f32(dir,g,TK.gdn_state[i],(size_t)H*D*D))return 1;
            if(read_f32(dir,c,TK.conv_hist[i],(size_t)3*QKV))return 1;
        }
    }
    printf("E10 STATE LOADED pos=%d\n",TK.pos); fflush(stdout);
    return 0;
}

int e5_save_state(const char *dir){
    write_i32(dir,"state_pos",TK.pos);
    for(int i=0;i<NL;i++){
        char n[64]; snprintf(n,sizeof(n),"L%02d",i);
        if(TK.L[i].full){
            char k[96],v[96],l[96];
            snprintf(k,sizeof(k),"k_cache_%s",n);
            snprintf(v,sizeof(v),"v_cache_%s",n);
            snprintf(l,sizeof(l),"kv_len_%s",n);
            write_f32(dir,k,TK.kcache[i/4],(size_t)TK.pos*HKV*HD);
            write_f32(dir,v,TK.vcache[i/4],(size_t)TK.pos*HKV*HD);
            write_i32(dir,l,TK.pos);
        }else{
            char g[96],c[96];
            snprintf(g,sizeof(g),"gdn_state_%s",n);
            snprintf(c,sizeof(c),"conv_hist_%s",n);
            write_f32(dir,g,TK.gdn_state[i],(size_t)H*D*D);
            write_f32(dir,c,TK.conv_hist[i],(size_t)3*QKV);
        }
    }
    return 0;
}

/* Returns next token (or -1 on error); fills feat6144=[L0,L16,L23] if non-NULL.
 * custom_emb: if non-NULL, use this HID-dim vector instead of token embedding
 * (used for injecting 64 visual tokens into Thinker's input sequence). */
int e5_step(int tok, const float *custom_emb, float *feat6144, int skip_lm){
    float *x=TK.x,*h=TK.h,*x1=TK.x1,*h2=TK.h2,*act=TK.act,*ao=TK.ao;
    if(custom_emb) memcpy(x,custom_emb,HID*sizeof(float));
    else {
        const unsigned short *er=TK.embed+(size_t)tok*HID;
        for(int d=0;d<HID;d++) x[d]=half2f(er[d]);
    }
    int pos=TK.pos;
    float cs[ROT],sn[ROT];
    for(int d=0;d<ROT;d++){float v=(float)pos*TK.inv_freq[d%(ROT/2)];cs[d]=cosf(v);sn[d]=sinf(v);}
    float e6_0[HID], e6_16[HID], e6_23[HID];
    for(int i=0;i<NL;i++){
        rmsnorm(x,TK.L[i].w_in,h,HID); rk_run(&TK.L[i].qkv,h);
        if(TK.L[i].full){
            float qp[QDIM],kp[KVDIM],vp[KVDIM];
            rk_out_f32(&TK.L[i].qkv,0,qp,QDIM);
            rk_out_f32(&TK.L[i].qkv,1,kp,KVDIM);
            rk_out_f32(&TK.L[i].qkv,2,vp,KVDIM);
            full_step(qp,kp,vp,TK.L[i].w_qnorm,TK.L[i].w_knorm,cs,sn,ao,
                      TK.kcache[i/4],TK.vcache[i/4],pos);
        }else{
            float a16[16],b16[16],qkv_f[QKV],z[HID];
            rk_out_f32(&TK.L[i].qkv,0,a16,16);
            rk_out_f32(&TK.L[i].qkv,1,b16,16);
            rk_out_f32(&TK.L[i].qkv,2,qkv_f,QKV);
            rk_out_f32(&TK.L[i].qkv,3,z,HID);
            gdn_step(qkv_f,z,b16,a16,TK.L[i].w_conv,TK.L[i].w_Alog,TK.L[i].w_dtb,
                     TK.L[i].w_gdn_norm,TK.conv_hist[i],TK.gdn_state[i],ao);
        }
        rk_run(&TK.L[i].o,ao);
        float o_f[HID]; rk_out_f32(&TK.L[i].o,0,o_f,HID);
        for(int d=0;d<HID;d++) x1[d]=x[d]+o_f[d];
        rmsnorm(x1,TK.L[i].w_post,h2,HID); rk_run(&TK.L[i].mu,h2);
        float g[FFN],u[FFN];
        rk_out_f32(&TK.L[i].mu,0,g,FFN); rk_out_f32(&TK.L[i].mu,1,u,FFN);
        for(int j=0;j<FFN;j+=4)
            vst1q_f32(act+j,vmulq_f32(vsilu_fast(vld1q_f32(g+j)),vld1q_f32(u+j)));
        rk_run(&TK.L[i].md,act);
        float d_f[HID]; rk_out_f32(&TK.L[i].md,0,d_f,HID);
        for(int d=0;d<HID;d++) x[d]=x1[d]+d_f[d];
        if(i==0) memcpy(e6_0,x,HID*sizeof(float));
        else if(i==16) memcpy(e6_16,x,HID*sizeof(float));
        else if(i==23) memcpy(e6_23,x,HID*sizeof(float));
    }
    int best=-1;
    if(TK.has_lm && !skip_lm){
        rmsnorm(x,TK.w_final,h,HID);
        float lm_alpha = getenv("E10_LM_ALPHA") ? atof(getenv("E10_LM_ALPHA")) : 0.5f;
        if(lm_alpha>0 && lm_alpha<1) for(int d=0;d<HID;d++) h[d]*=lm_alpha;
        if(getenv("E10_HEAD_DIAG")){
            double n2=0; for(int d=0;d<HID;d++) n2+=h[d]*h[d];
            double x2=0; for(int d=0;d<HID;d++) x2+=(double)x[d]*x[d];
            printf("E10 HEAD_DIAG pos=%d x_norm=%.4f h_norm=%.4f\n",pos,sqrt(x2),sqrt(n2)); fflush(stdout);
            FILE *df=fopen("/data/local/tmp/rkllm-npu/e10_final_h.bin","wb");
            if(df){fwrite(h,sizeof(float),HID,df);fclose(df);}
        }
        best=0; float bv=-1e30f;
        for(int k=0;k<LMS;k++){
            rk_run(&TK.lm[k],h);
            signed char *o=(signed char*)TK.lm[k].omem[0]->virt_addr;
            float sc=TK.lm[k].osc[0]; int zp=TK.lm[k].ozp[0];
            for(int v=0;v<VCHUNK;v++){
                float val=(float)(o[v]-zp)*sc/lm_alpha;
                if(val>bv){bv=val;best=k*VCHUNK+v;}
            }
        }
    }
    if(feat6144){
        memcpy(feat6144,e6_0,HID*sizeof(float));
        memcpy(feat6144+HID,e6_16,HID*sizeof(float));
        memcpy(feat6144+2*HID,e6_23,HID*sizeof(float));
    }
    TK.pos++;
    return best;
}
#endif /* E10_LIB */
