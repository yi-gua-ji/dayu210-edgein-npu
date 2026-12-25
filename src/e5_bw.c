// E5.2: DDR read bandwidth upper bound on DAYU210
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
static double now_ms(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec*1000.0+ts.tv_nsec/1e6;}
int main(void){
    const size_t SZ = 128u * 1024 * 1024;  // 128 MB
    unsigned char *buf = (unsigned char *)malloc(SZ);
    for(size_t i=0;i<SZ;i++) buf[i]=(unsigned char)(i*131u);
    const int REP = 16;  // 2 GB total
    for(int nth=1;nth<=8;nth*=2){
        omp_set_num_threads(nth);
        double t0=now_ms();
        unsigned long long sum=0;
        for(int r=0;r<REP;r++){
            #pragma omp parallel for reduction(+:sum) schedule(static)
            for(size_t off=0;off<SZ;off+=4096){
                const unsigned char *p=buf+off;
                unsigned long long s=0;
                for(int k=0;k<4096;k+=64) s+=p[k];
                sum+=s;
            }
        }
        double dt=now_ms()-t0;
        double gb=(double)SZ*REP/1e9;
        printf("threads=%d  read=%.2f GB  time=%.1f ms  bandwidth=%.2f GB/s  (sum=%llu)\n",
               nth,gb,dt,gb/(dt/1000.0),sum);
    }
    return 0;
}
