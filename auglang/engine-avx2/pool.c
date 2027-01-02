// One dispatching caller. Workers consume disjoint contiguous output rows.
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include <stdatomic.h>
typedef unsigned char u8;
static inline float half(const u8 *p) {
    uint16_t w;
    memcpy(&w,p,2);
    return _cvtsh_ss(w);
}
static inline __m256i octet(const u8 *p) {
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p));
}
static inline __m256i extract(__m256i x,int shift,int mask) {
    return _mm256_and_si256(_mm256_srlv_epi32(x,_mm256_set1_epi32(shift)),_mm256_set1_epi32(mask));
}
static inline __m256 scale(__m256i q,float d,float m) {
    return _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(q),_mm256_set1_ps(d)),_mm256_set1_ps(m));
}
static inline __m256 unpack(const u8 *p,int t,int i) {
    if(t==0) return _mm256_loadu_ps((const float*)(p+4*i));
    if(t==30) {
        __m128i w=_mm_loadu_si128((const __m128i*)(p+2*i));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w),16));
    }
    if(t==8) {
        __m256i q=_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(p+2+i)));
        return scale(q,half(p),0);
    }
    int g=i/32;
    if(t==12) {
        int a=p[4+g%4],b=p[8+g%4],c=p[12+g%4];
        int s=g<4?a&63:(c&15)+16*(a>>6);
        int m=g<4?b&63:(c>>4)+16*(b>>6);
        __m256i q=extract(octet(p+16+g/2*32+i%32),4*(g%2),15);
        return scale(q,half(p)*s,half(p+2)*m);
    }
    if(t==10) {
        int a=p[i/16];
        __m256i q=extract(octet(p+16+i/128*32+i%32),2*(g%4),3);
        return scale(q,half(p+80)*(a&15),half(p+82)*(a>>4));
    }
    __m256i lo=extract(octet(p+i/128*64+i%64),4*(i/64%2),15);
    __m256i hi=extract(octet(p+128+i/128*32+i%32),2*(g%4),3);
    __m256i q=_mm256_sub_epi32(_mm256_or_si256(lo,_mm256_slli_epi32(hi,4)),_mm256_set1_epi32(32));
    return scale(q,half(p+208)*(int8_t)p[192+i/16],0);
}
typedef struct {const u8 *w; const double *x; double *y; int n,r,t,step,bytes;} Job;
static Job job;
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go=PTHREAD_COND_INITIALIZER, done=PTHREAD_COND_INITIALIZER;
static int workers, pending, stop;
static uint64_t epoch;
static pthread_t threads[31];
static _Atomic int started;
static void run(Job a,int rank,int total) {
    int first=(int64_t)a.r*rank/total,last=(int64_t)a.r*(rank+1)/total;
    size_t stride=(size_t)(a.n/a.step)*a.bytes;
    for(int row=first;row<last;row++) {
        const u8 *p=a.w+stride*row;
        __m256d low=_mm256_setzero_pd(),high=_mm256_setzero_pd();
        for(int i=0;i<a.n;i+=a.step,p+=a.bytes) {
            for(int j=0;j<a.step;j+=8) {
                __m256 q=unpack(p,a.t,j);
                low=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(q)),_mm256_loadu_pd(a.x+i+j),low);
                high=_mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(q,1)),_mm256_loadu_pd(a.x+i+j+4),high);
            }
        }
        double s[4];
        _mm256_storeu_pd(s,_mm256_add_pd(low,high));
        a.y[row]=(s[0]+s[2])+(s[1]+s[3]);
    }
}
static void *worker(void *arg) {
    uint64_t seen=0;
    pthread_mutex_lock(&mu);
    for(;;) {
        while(!stop && seen==epoch) pthread_cond_wait(&go,&mu);
        if(stop) break;
        seen=epoch;
        Job copy=job;
        pthread_mutex_unlock(&mu);
        run(copy,(intptr_t)arg,workers);
        pthread_mutex_lock(&mu);
        if(--pending==0) pthread_cond_signal(&done);
    }
    pthread_mutex_unlock(&mu);
    return NULL;
}
int64_t pool_close(void) {
    pthread_mutex_lock(&mu);
    stop=1;
    pthread_cond_broadcast(&go);
    pthread_mutex_unlock(&mu);
    for(int i=0;i<started;i++)pthread_join(threads[i],NULL);
    return started;
}
int64_t pool_open(int64_t n) {
    if(n<1||n>32||workers)return -1;
    workers=n;
    for(int i=1;i<workers;i++){
        if(pthread_create(&threads[i-1],NULL,worker,(void*)(intptr_t)i)){
            pool_close();return -1;
        }
        started++;
    }
    return started;
}
int64_t pool_count(void){return started;}
int64_t pool_mul(int64_t addr,int64_t x,int64_t y,int64_t n,int64_t r,int64_t t,int64_t single) {
    int step=t==0||t==30?8:t==8?32:256;
    int bytes=t==0?32:t==30?16:t==8?34:t==10?84:t==12?144:t==14?210:0;
    if(!bytes||!workers||stop||n<=0||n%step||n>65536||r<=0||r>262144)return -1;
    Job a={(const u8*)addr,(const double*)x,(double*)y,n,r,t,step,bytes};
    if(single||workers==1||r<64){run(a,0,1);return 0;}
    pthread_mutex_lock(&mu);
    job=a;pending=workers-1;epoch++;
    pthread_cond_broadcast(&go);
    pthread_mutex_unlock(&mu);
    run(a,0,workers);
    pthread_mutex_lock(&mu);
    while(pending)pthread_cond_wait(&done,&mu);
    pthread_mutex_unlock(&mu);
    return 0;
}
