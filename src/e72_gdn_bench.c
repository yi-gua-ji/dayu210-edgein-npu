// E7.2: CPU-only GatedDeltaNet microbenchmark (no NPU / no RKNN).
// Modes: s1=scalar single-step, n1=NEON single-step,
//        b16/b32/b64/b128 = chunked delta-rule with chunk size 16/32/64/128.
// Usage: e72_gdn_bench <data_dir> [runs]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <arm_neon.h>
#include <omp.h>

#define H 16
#define D 128
#define QKV 6144
#define HID 2048
#define M 256
#define MAXCH 128
#define EPS 1e-6f
#define LT 1.4426950408889634f

static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
static inline float fast_exp(float x){return exp2f(x*LT);}
static inline float sigmoid(float x){return 1.0f/(1.0f+fast_exp(-x));}
static inline float softplus(float x){return x>20.0f?x:log1pf(fast_exp(x));}
static int g_fast_silu = 0;
static inline float32x4_t vexp2_f(float32x4_t x){
    float v[4]; vst1q_f32(v,x);
    for(int i=0;i<4;i++) v[i]=exp2f(v[i]);
    return vld1q_f32(v);
}
static inline float32x4_t vexp2_neon(float32x4_t x){
    x = vmaxq_f32(vdupq_n_f32(-126.0f), vminq_f32(vdupq_n_f32(60.0f), x));
    float32x4_t n = vrndq_f32(x), f = vsubq_f32(x, n);
    float32x4_t l = vmulq_f32(f, vdupq_n_f32(0.6931471805599453f));
    float32x4_t l2 = vmulq_f32(l,l);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(1.0f), l, vdupq_n_f32(0.5f));
    p = vfmaq_f32(p, l2, vdupq_n_f32(0.1666666666666667f));
    p = vfmaq_f32(p, vmulq_f32(l2,l2), vdupq_n_f32(0.0416666666666667f));
    p = vaddq_f32(p, l);
    int32x4_t ei = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(vreinterpretq_f32_s32(ei), p);
}
static inline float32x4_t vsigmoid_fast(float32x4_t x){
    float32x4_t e;
    if(g_fast_silu) e = vexp2_neon(vmulq_f32(vnegq_f32(x), vdupq_n_f32(LT)));
    else            e = vexp2_f(vmulq_f32(vnegq_f32(x), vdupq_n_f32(LT)));
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), e);
    if(g_fast_silu){
        float32x4_t r = vrecpeq_f32(d);
        r = vmulq_f32(r, vrecpsq_f32(d, r));
        return vmulq_f32(r, vrecpsq_f32(d, r));
    }
    return vdupq_n_f32(1.0f)/d;
}
static inline float32x4_t vsilu_fast(float32x4_t x){return vmulq_f32(x,vsigmoid_fast(x));}
static float *load_f32(const char *dir,const char *name,size_t n){
    char p[640]; snprintf(p,sizeof(p),"%s/%s.bin",dir,name);
    FILE *f=fopen(p,"rb"); if(!f){printf("missing %s\n",p);exit(1);}
    float *a=(float*)malloc(n*sizeof(float));
    if(fread(a,sizeof(float),n,f)!=n){printf("short read %s\n",p);exit(1);}
    fclose(f); return a;
}
static double cosine(const float *a,const float *b,size_t n){
    double d=0,na=0,nb=0;
    for(size_t i=0;i<n;i++){d+=(double)a[i]*b[i];na+=(double)a[i]*a[i];nb+=(double)b[i]*b[i];}
    return d/(sqrt(na)*sqrt(nb)+1e-30);
}
static double maxdiff(const float *a,const float *b,size_t n){
    double mx=0; for(size_t i=0;i<n;i++){double d=fabs((double)a[i]-b[i]);if(d>mx)mx=d;} return mx;
}
static void conv_pre(const float *qkv,const float *wc,float *mqkv){
    static float32x4_t W[QKV];
    for(int c4=0;c4<QKV/4;c4++) for(int k=0;k<4;k++){
        float v[4]={wc[(c4*4+0)*4+k],wc[(c4*4+1)*4+k],wc[(c4*4+2)*4+k],wc[(c4*4+3)*4+k]};
        W[c4*4+k]=vld1q_f32(v);
    }
    #pragma omp parallel for schedule(static)
    for(int t=0;t<M;t++){
        const float *x0=(t>=3)?(qkv+(t-3)*QKV):NULL;
        const float *x1=(t>=2)?(qkv+(t-2)*QKV):NULL;
        const float *x2=(t>=1)?(qkv+(t-1)*QKV):NULL;
        const float *x3=qkv+t*QKV;
        float *out=mqkv+t*QKV;
        for(int c4=0;c4<QKV/4;c4++){
            int c=c4*4;
            float32x4_t s=vmulq_f32(W[c4*4+3],vld1q_f32(x3+c));
            if(x2) s=vfmaq_f32(s,W[c4*4+2],vld1q_f32(x2+c));
            if(x1) s=vfmaq_f32(s,W[c4*4+1],vld1q_f32(x1+c));
            if(x0) s=vfmaq_f32(s,W[c4*4+0],vld1q_f32(x0+c));
            vst1q_f32(out+c,vsilu_fast(s));
        }
    }
}
static void norm_gate_row(float *cp,const float *zp,const float *nw){
    float var=0; for(int d=0;d<D;d++) var+=cp[d]*cp[d];
    float32x4_t r=vdupq_n_f32(1.0f/sqrtf(var/D+EPS));
    for(int d=0;d<D;d+=4){
        float32x4_t c=vld1q_f32(cp+d),nwv=vld1q_f32(nw+d);
        vst1q_f32(cp+d,vmulq_f32(nwv,vmulq_f32(vmulq_f32(c,r),vsilu_fast(vld1q_f32(zp+d)))));
    }
}

// Single-step recurrence: use_neon=0 scalar FP32, use_neon=1 NEON dot products.
static void gdn_single(const float *mqkv,const float *z,const float *b,const float *a,
                       const float *Alog,const float *dtb,const float *nw,float *core,float *state,int use_neon){
    const float qscale=1.0f/sqrtf((float)D);
    #pragma omp parallel for schedule(static)
    for(int h=0;h<H;h++){
        float *Sh=state+h*D*D;
        for(int t=0;t<M;t++){
            const float *src=mqkv+t*QKV;
            const float *q0=src+h*D, *k0=src+D*H+h*D, *v0=src+2*D*H+h*D;
            float q[D],k[D],sq=0,sk=0;
            if(use_neon){
                float32x4_t vsq=vdupq_n_f32(0.0f),vsk=vdupq_n_f32(0.0f);
                for(int d=0;d<D;d+=4){
                    float32x4_t qv=vld1q_f32(q0+d),kv=vld1q_f32(k0+d);
                    vst1q_f32(q+d,qv); vst1q_f32(k+d,kv);
                    vsq=vfmaq_f32(vsq,qv,qv); vsk=vfmaq_f32(vsk,kv,kv);
                }
                sq=vaddvq_f32(vsq); sk=vaddvq_f32(vsk);
            } else {
                for(int d=0;d<D;d++){q[d]=q0[d];k[d]=k0[d];sq+=q[d]*q[d];sk+=k[d]*k[d];}
            }
            float rq=qscale/sqrtf(sq+EPS), rk=1.0f/sqrtf(sk+EPS);
            float beta=sigmoid(b[t*H+h]);
            float ed=fast_exp(-expf(Alog[h])*softplus(a[t*H+h]+dtb[h]));
            float *cp=core+(t*H+h)*D;
            if(use_neon){
                float32x4_t vrq=vdupq_n_f32(rq),vrk=vdupq_n_f32(rk);
                float32x4_t vn[D/4],vpred[D/4],qs[D/4],edv=vdupq_n_f32(ed);
                float qk=0;
                for(int d=0;d<D/4;d++){
                    vst1q_f32(q+d*4,vmulq_f32(vld1q_f32(q+d*4),vrq));
                    vst1q_f32(k+d*4,vmulq_f32(vld1q_f32(k+d*4),vrk));
                    vpred[d]=vdupq_n_f32(0.0f); qs[d]=vdupq_n_f32(0.0f);
                }
                for(int d=0;d<D;d++) qk+=q[d]*k[d];
                // core = q^T S_new = ed*(q^T S_old) + beta*(q.k)*vn, fused in pass 1
                for(int aa=0;aa<D;aa++){
                    float32x4_t kv=vdupq_n_f32(ed*k[aa]), qa=vdupq_n_f32(q[aa]);
                    const float *Sa=Sh+aa*D;
                    for(int d=0;d<D/4;d++){
                        float32x4_t sv=vld1q_f32(Sa+d*4);
                        vpred[d]=vfmaq_f32(vpred[d],kv,sv);
                        qs[d]=vfmaq_f32(qs[d],qa,sv);
                    }
                }
                float32x4_t bqk=vdupq_n_f32(beta*qk);
                for(int d=0;d<D/4;d++){
                    vn[d]=vsubq_f32(vld1q_f32(v0+d*4),vpred[d]);
                    vst1q_f32(cp+d*4,vfmaq_f32(vmulq_f32(edv,qs[d]),bqk,vn[d]));
                }
                for(int aa=0;aa<D;aa++){
                    float32x4_t ka=vdupq_n_f32(beta*k[aa]);
                    float *Sa=Sh+aa*D;
                    for(int d=0;d<D/4;d++){
                        float32x4_t nrow=vfmaq_f32(vmulq_f32(edv,vld1q_f32(Sa+d*4)),ka,vn[d]);
                        vst1q_f32(Sa+d*4,nrow);
                    }
                }
            } else {
                float vpred[D],vn[D];
                for(int d=0;d<D;d++){
                    q[d]*=rq; k[d]*=rk; vpred[d]=0;
                }
                for(int aa=0;aa<D;aa++){
                    float kv=ed*k[aa]; const float *Sa=Sh+aa*D;
                    for(int d=0;d<D;d++) vpred[d]+=kv*Sa[d];
                }
                for(int d=0;d<D;d++) vn[d]=v0[d]-vpred[d];
                for(int aa=0;aa<D;aa++){
                    float ka=beta*k[aa]; float *Sa=Sh+aa*D;
                    for(int d=0;d<D;d++) Sa[d]=ed*Sa[d]+ka*vn[d];
                }
                memset(cp,0,D*sizeof(float));
                for(int aa=0;aa<D;aa++){
                    float qa=q[aa]; const float *Sa=Sh+aa*D;
                    for(int d=0;d<D;d++) cp[d]+=qa*Sa[d];
                }
            }
            if(getenv("E72_DIAG") && t==0 && h==0){
                float qk=0; for(int d=0;d<D;d++) qk+=q[d]*k[d];
                printf("E72DIAG h0 t0 sq=%.6f sk=%.6f rq=%.6f rk=%.6f beta=%.6f ed=%.6f qk=%.6f v0=%.6f,%.6f,%.6f cp=%.6f,%.6f,%.6f\n",
                       sq,sk,rq,rk,beta,ed,qk,v0[0],v0[1],v0[2],cp[0],cp[1],cp[2]);
                char p[640];
                snprintf(p,sizeof(p),"./e72_data/d_cpn0.bin"); FILE *f=fopen(p,"wb"); if(f){fwrite(cp,sizeof(float),D,f);fclose(f);}
                snprintf(p,sizeof(p),"./e72_data/d_z0.bin");   f=fopen(p,"wb"); if(f){fwrite(z+(t*H+h)*D,sizeof(float),D,f);fclose(f);}
                snprintf(p,sizeof(p),"./e72_data/d_nw0.bin");  f=fopen(p,"wb"); if(f){fwrite(nw,sizeof(float),D,f);fclose(f);}
                fflush(stdout);
            }
            norm_gate_row(cp,z+(t*H+h)*D,nw);
        }
    }
}

// Chunked delta-rule kernel (adapted verbatim from e4b_model.c, CH -> runtime g_ch).
static int g_ch = 64;
typedef struct { float *mqkv,*beta,*gcum,*decay,*qh,*kh,*vh,*eg,*inv_eg; } Sc;
static void sc_init(Sc *s,int ch){
    s->mqkv=(float*)malloc(ch*QKV*sizeof(float));
    s->beta=(float*)malloc(ch*H*sizeof(float));
    s->gcum=(float*)malloc(ch*H*sizeof(float));
    s->eg=(float*)malloc(ch*H*sizeof(float));
    s->inv_eg=(float*)malloc(ch*H*sizeof(float));
    s->decay=(float*)malloc((size_t)ch*ch*H*sizeof(float));
    s->qh=(float*)malloc((size_t)H*ch*D*sizeof(float));
    s->kh=(float*)malloc((size_t)H*ch*D*sizeof(float));
    s->vh=(float*)malloc((size_t)H*ch*D*sizeof(float));
}
static void gdn_blocked(const float *qkv,const float *z,const float *b,const float *a,
                        const float *wc,const float *Alog,const float *dtb,const float *nw,
                        float *core,float *state,const float *conv_hist,Sc *sc){
    const int CH=g_ch;
    float *mqkv=sc->mqkv,*beta=sc->beta,*gcum=sc->gcum,*decay=sc->decay;
    float *eg=sc->eg,*qh=sc->qh,*kh=sc->kh,*vh=sc->vh;
    static float32x4_t W[QKV];
    for(int c4=0;c4<QKV/4;c4++) for(int k=0;k<4;k++){
        float v[4]={wc[(c4*4+0)*4+k],wc[(c4*4+1)*4+k],wc[(c4*4+2)*4+k],wc[(c4*4+3)*4+k]};
        W[c4*4+k]=vld1q_f32(v);
    }
    const float qscale=1.0f/sqrtf((float)D);
    for(int cs=0;cs<M;cs+=CH){
        int cm=M-cs<CH?M-cs:CH;
        const float *qkv_c=qkv+cs*QKV,*z_c=z+cs*HID,*b_c=b+cs*H,*a_c=a+cs*H;
        float *core_c=core+cs*HID;
        #pragma omp parallel for schedule(static)
        for(int t=0;t<cm;t++){
            float *out=mqkv+t*QKV; int r=cs+t;
            const float *x0=(r>=3)?(qkv+(r-3)*QKV):(conv_hist+r*QKV);
            const float *x1=(r>=2)?(qkv+(r-2)*QKV):(conv_hist+(r+1)*QKV);
            const float *x2=(r>=1)?(qkv+(r-1)*QKV):(conv_hist+2*QKV);
            const float *x3=qkv+r*QKV;
            for(int c4=0;c4<QKV/4;c4++){
                int c=c4*4;
                float32x4_t s=vmulq_f32(W[c4*4+3],vld1q_f32(x3+c));
                s=vfmaq_f32(s,W[c4*4+2],vld1q_f32(x2+c));
                s=vfmaq_f32(s,W[c4*4+1],vld1q_f32(x1+c));
                s=vfmaq_f32(s,W[c4*4+0],vld1q_f32(x0+c));
                vst1q_f32(out+c,vsilu_fast(s));
            }
        }
        #pragma omp parallel for schedule(static)
        for(int h=0;h<H;h++){
            float gacc=0,negA=-expf(Alog[h]);
            for(int t=0;t<cm;t++){
                beta[t*H+h]=sigmoid(b_c[t*H+h]);
                gacc+=negA*softplus(a_c[t*H+h]+dtb[h]);
                gcum[t*H+h]=gacc; eg[t*H+h]=fast_exp(gacc);
                for(int j=0;j<=t;j++) decay[(h*CH+t)*CH+j]=fast_exp(gacc-gcum[j*H+h]);
            }
            for(int t=0;t<cm;t++){
                const float *src=mqkv+t*QKV;
                float *qp=qh+(h*CH+t)*D,*kp=kh+(h*CH+t)*D,*vp=vh+(h*CH+t)*D;
                float32x4_t sq=vdupq_n_f32(0.0f),sk=vdupq_n_f32(0.0f);
                for(int d=0;d<D;d+=4){
                    float32x4_t qv=vld1q_f32(src+h*D+d),kv=vld1q_f32(src+D*H+h*D+d);
                    vst1q_f32(qp+d,qv); vst1q_f32(kp+d,kv);
                    vst1q_f32(vp+d,vld1q_f32(src+2*D*H+h*D+d));
                    sq=vfmaq_f32(sq,qv,qv); sk=vfmaq_f32(sk,kv,kv);
                }
                float rq=qscale/sqrtf(vaddvq_f32(sq)+EPS),rk=1.0f/sqrtf(vaddvq_f32(sk)+EPS);
                float32x4_t vrq=vdupq_n_f32(rq),vrk=vdupq_n_f32(rk);
                for(int d=0;d<D;d+=4){
                    vst1q_f32(qp+d,vmulq_f32(vld1q_f32(qp+d),vrq));
                    vst1q_f32(kp+d,vmulq_f32(vld1q_f32(kp+d),vrk));
                }
            }
            float A[MAXCH][MAXCH],kb[MAXCH][D],vb[MAXCH][D],vt[MAXCH][D],QK[MAXCH][MAXCH];
            for(int i=0;i<cm;i++) for(int j=0;j<cm;j++) A[i][j]=0;
            for(int i=0;i<cm;i++){
                float bi=beta[i*H+h];
                const float *khi=kh+(h*CH+i)*D, *vhi=vh+(h*CH+i)*D;
                for(int d=0;d<D;d++){kb[i][d]=khi[d]*bi; vb[i][d]=vhi[d]*bi;}
            }
            for(int i=0;i<cm;i++) for(int j=0;j<=i;j++){
                float32x4_t acc=vdupq_n_f32(0.0f);
                const float32x4_t *kbi=(const float32x4_t*)kb[i],*kj=(const float32x4_t*)(kh+(h*CH+j)*D);
                for(int d=0;d<D/4;d++) acc=vfmaq_f32(acc,kbi[d],kj[d]);
                A[i][j]=(j<i)?(-vaddvq_f32(acc)*decay[(h*CH+i)*CH+j]):0.0f;
            }
            for(int i=1;i<cm;i++) for(int j=0;j<i;j++){
                float s=0; for(int m=j;m<i;m++) s+=A[i][m]*A[m][j]; A[i][j]+=s;
            }
            for(int i=0;i<cm;i++) A[i][i]+=1.0f;
            for(int i=0;i<cm;i++){
                float32x4_t *vti=(float32x4_t*)vt[i];
                for(int d=0;d<D/4;d++) vti[d]=vdupq_n_f32(0.0f);
                for(int j=0;j<=i;j++){
                    float32x4_t av=vdupq_n_f32(A[i][j]);
                    float32x4_t *vbj=(float32x4_t*)vb[j];
                    for(int d=0;d<D/4;d++) vti[d]=vfmaq_f32(vti[d],av,vbj[d]);
                }
            }
            for(int i=0;i<cm;i++){
                const float32x4_t *qp=(const float32x4_t*)(qh+(h*CH+i)*D);
                for(int j=0;j<=i;j++){
                    const float32x4_t *kj=(const float32x4_t*)(kh+(h*CH+j)*D);
                    float32x4_t acc=vdupq_n_f32(0.0f);
                    for(int e=0;e<D/4;e++) acc=vfmaq_f32(acc,qp[e],kj[e]);
                    QK[i][j]=vaddvq_f32(acc)*decay[(h*CH+i)*CH+j];
                }
                for(int j=i+1;j<cm;j++) QK[i][j]=0;
            }
            float *S=state+h*D*D;
            float kcd[MAXCH][D],vnew[MAXCH][D];
            int zero_state=(cs==0);
            float (*vn)[D]=zero_state?vt:vnew;
            if(!zero_state){
                for(int i=0;i<cm;i++){
                    float32x4_t *kcdi=(float32x4_t*)kcd[i];
                    for(int d=0;d<D/4;d++) kcdi[d]=vdupq_n_f32(0.0f);
                    for(int j=0;j<=i;j++){
                        float av=A[i][j]*eg[j*H+h]; float32x4_t avv=vdupq_n_f32(av);
                        float32x4_t *kbj=(float32x4_t*)kb[j];
                        for(int d=0;d<D/4;d++) kcdi[d]=vfmaq_f32(kcdi[d],avv,kbj[d]);
                    }
                    float32x4_t *vpi=(float32x4_t*)vnew[i];
                    float32x4_t *coi=(float32x4_t*)(core_c+(i*H+h)*D);
                    float egi=eg[i*H+h];
                    for(int d=0;d<D/4;d++){vpi[d]=vdupq_n_f32(0.0f);coi[d]=vdupq_n_f32(0.0f);}
                    for(int j=0;j<D;j++){
                        float32x4_t kcdv=vdupq_n_f32(kcd[i][j]);
                        float32x4_t qegv=vdupq_n_f32(qh[(h*CH+i)*D+j]*egi);
                        const float32x4_t *Sj=(const float32x4_t*)(S+j*D);
                        for(int d=0;d<D/4;d++){
                            vpi[d]=vfmaq_f32(vpi[d],kcdv,Sj[d]);
                            coi[d]=vfmaq_f32(coi[d],qegv,Sj[d]);
                        }
                    }
                    float32x4_t *vti=(float32x4_t*)vt[i];
                    for(int d=0;d<D/4;d++) vpi[d]=vsubq_f32(vti[d],vpi[d]);
                    for(int j=0;j<=i;j++){
                        float32x4_t av=vdupq_n_f32(QK[i][j]);
                        float32x4_t *vnj=(float32x4_t*)vnew[j];
                        for(int d=0;d<D/4;d++) coi[d]=vfmaq_f32(coi[d],av,vnj[d]);
                    }
                }
            } else {
                for(int i=0;i<cm;i++){
                    float32x4_t *coi=(float32x4_t*)(core_c+(i*H+h)*D);
                    for(int d=0;d<D/4;d++) coi[d]=vdupq_n_f32(0.0f);
                    for(int j=0;j<=i;j++){
                        float32x4_t av=vdupq_n_f32(QK[i][j]);
                        float32x4_t *vtj=(float32x4_t*)vt[j];
                        for(int d=0;d<D/4;d++) coi[d]=vfmaq_f32(coi[d],av,vtj[d]);
                    }
                }
            }
            float glast=gcum[(cm-1)*H+h],ed=eg[(cm-1)*H+h];
            float kd[MAXCH];
            for(int i=0;i<cm;i++) kd[i]=fast_exp(glast-gcum[i*H+h]);
            for(int a=0;a<D;a++) for(int d=0;d<D;d+=4){
                float32x4_t sv=vmulq_f32(vld1q_f32(S+a*D+d),vdupq_n_f32(ed));
                for(int i=0;i<cm;i++){
                    float32x4_t kv=vdupq_n_f32(kh[(h*CH+i)*D+a]*kd[i]);
                    sv=vfmaq_f32(sv,kv,vld1q_f32(vn[i]+d));
                }
                vst1q_f32(S+a*D+d,sv);
            }
        }
        #pragma omp parallel for schedule(static)
        for(int t=0;t<cm;t++) for(int h=0;h<H;h++)
            norm_gate_row(core_c+(t*H+h)*D,z_c+(t*H+h)*D,nw);
    }
}
static double median(double *a,int n){for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(a[j]<a[i]){double t=a[i];a[i]=a[j];a[j]=t;}return a[n/2];}

int main(int argc,char **argv){
    if(argc<2){printf("usage: %s <data_dir> [runs]\n",argv[0]);return 1;}
    const char *dir=argv[1];
    int NRUN=argc>2?atoi(argv[2]):5;
    g_fast_silu = (getenv("E72_FAST_SILU") != NULL);
    float *qkv=load_f32(dir,"qkv_raw",(size_t)M*QKV);
    float *z=load_f32(dir,"z",(size_t)M*HID);
    float *b=load_f32(dir,"b",(size_t)M*H);
    float *a=load_f32(dir,"a",(size_t)M*H);
    float *wc=load_f32(dir,"w_conv1d",(size_t)QKV*4);
    float *Alog=load_f32(dir,"w_A_log",H);
    float *dtb=load_f32(dir,"w_dt_bias",H);
    float *nw=load_f32(dir,"w_gdn_norm",D);
    float *ref_normed=load_f32(dir,"ref_normed",(size_t)M*HID);
    float *ref_state=load_f32(dir,"ref_state",(size_t)H*D*D);
    float *mqkv=(float*)malloc((size_t)M*QKV*sizeof(float));
    float *conv_hist=(float*)calloc(3*QKV,sizeof(float));
    Sc sc; sc_init(&sc,MAXCH);
    printf("E7.2 GDN-CPU-BENCH runs=%d threads=%d fast_silu=%d\n",NRUN,omp_get_max_threads(),g_fast_silu);fflush(stdout);
    const char *names[]={"s1","n1","b16","b32","b64","b128"};
    const int chunks[]={1,1,16,32,64,128};
    for(int m=0;m<6;m++){
        int ch=chunks[m]; g_ch=ch;
        float *core=(float*)malloc((size_t)M*HID*sizeof(float));
        float *state=(float*)calloc((size_t)H*D*D,sizeof(float));
        double ms[64];
        for(int r=-1;r<NRUN;r++){
            memset(state,0,(size_t)H*D*D*sizeof(float));
            if(m==0 && r==0 && getenv("E72_DUMP")){
                char p[640]; snprintf(p,sizeof(p),"%s/c_mqkv.bin",dir);
                FILE *f=fopen(p,"wb"); if(f){fwrite(mqkv,sizeof(float),(size_t)M*QKV,f);fclose(f);}
            }
            double t0=now_ms();
            if(m<2){
                conv_pre(qkv,wc,mqkv);
                gdn_single(mqkv,z,b,a,Alog,dtb,nw,core,state,m==1);
            } else {
                gdn_blocked(qkv,z,b,a,wc,Alog,dtb,nw,core,state,conv_hist,&sc);
            }
            double dt=now_ms()-t0;
            if(r>=0) ms[r]=dt;
        }
        if(m==0 && getenv("E72_DUMP")){
            char p[640]; snprintf(p,sizeof(p),"%s/c_s1.bin",dir);
            FILE *f=fopen(p,"wb"); if(f){fwrite(core,sizeof(float),(size_t)M*HID,f);fclose(f);}
            snprintf(p,sizeof(p),"%s/state_s1.bin",dir);
            f=fopen(p,"wb"); if(f){fwrite(state,sizeof(float),(size_t)H*D*D,f);fclose(f);}
        }
        double med=median(ms,NRUN),p95=ms[NRUN-1];
        if(m==1 && getenv("E72_PROF")){
            double tc=0, tn=0;
            for(int r=0;r<3;r++){
                double t0=now_ms(); conv_pre(qkv,wc,mqkv); tc+=now_ms()-t0;
                t0=now_ms();
                #pragma omp parallel for schedule(static)
                for(int t=0;t<M;t++) for(int h=0;h<H;h++)
                    norm_gate_row(mqkv+(t*H+h)*D, z+(t*H+h)*D, nw);
                tn+=now_ms()-t0;
            }
            printf("E72-PROF conv=%.2f ms norm_gate=%.2f ms state_recur~%.2f ms\n",
                   tc/3, tn/3, med - tc/3 - tn/3);
        }
        double c_out=cosine(core,ref_normed,(size_t)M*HID);
        double c_st=cosine(state,ref_state,(size_t)H*D*D);
        double d_st=maxdiff(state,ref_state,(size_t)H*D*D);
        printf("%-5s ch=%3d median=%7.2f ms p95=%7.2f ms  %6.1f tok/s  out_cos=%.6f state_cos=%.6f state_maxdiff=%.5f\n",
               names[m],ch,med,p95,M/(med/1000.0),c_out,c_st,d_st);
        fflush(stdout);
        free(core); free(state);
    }
    return 0;
}
