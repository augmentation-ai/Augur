#define _GNU_SOURCE
// Linux x86-64 AVX2 backend. One synchronous caller owns this fixed pool.
#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef __m256i V;
typedef struct { V low, high; } Table;
static Table lut[1728];
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready=PTHREAD_COND_INITIALIZER, done=PTHREAD_COND_INITIALIZER;
static int stop, cursor, end, grain, remaining;
static pthread_t threads[16];
static int workers, task, rows, cols;
static const uint8_t *matrix;
static void *output;
static const double *input;
static inline int mask4(uint32_t x) {
    return (((x & 0x01010101u)*0x01020408u)>>24)&15;
}
// Transpose four output quarters to 32 adjacent rows and encode +/- masks.
static void pack(int tile) {
    uint8_t *dst=(uint8_t*)output+tile*8*cols;
    for(int k=0;k<32;k++){
        int r=tile*32+k, quarter=rows/4;
        const uint8_t *src=matrix+(r%quarter)*cols;
        for(int j=0;j<cols;j+=4){
            uint32_t v;
            memcpy(&v,src+j,4);
            v >>= 2*(r/quarter);
            dst[8*j+k]=(uint8_t)(mask4(v>>1) | (mask4(~(v|(v>>1)))<<4));
        }
    }
}
static void product(int tile) {
    const uint8_t *src=matrix+tile*8*cols;
    V mask=_mm256_set1_epi8(15);
    V sums[4]={0};
    for(int j=0;j<cols/4;j+=64){
        V l=_mm256_setzero_si256(), h=l;
        for(int k=j;k<j+64;k++){
            V w=_mm256_loadu_si256((const V*)(src+k*32));
            V p=_mm256_and_si256(w,mask);
            V n=_mm256_and_si256(_mm256_srli_epi16(w,4),mask);
            V a=_mm256_shuffle_epi8(lut[k].low,p), b=_mm256_shuffle_epi8(lut[k].high,p);
            V c=_mm256_shuffle_epi8(lut[k].low,n), d=_mm256_shuffle_epi8(lut[k].high,n);
            l=_mm256_add_epi16(l,_mm256_sub_epi16(_mm256_unpacklo_epi8(a,b),_mm256_unpacklo_epi8(c,d)));
            h=_mm256_add_epi16(h,_mm256_sub_epi16(_mm256_unpackhi_epi8(a,b),_mm256_unpackhi_epi8(c,d)));
        }
        // 64 groups * 4 * 127 fits signed 16 bits.
        sums[0]=_mm256_add_epi32(sums[0],_mm256_cvtepi16_epi32(_mm256_castsi256_si128(l)));
        sums[1]=_mm256_add_epi32(sums[1],_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h)));
        sums[2]=_mm256_add_epi32(sums[2],_mm256_cvtepi16_epi32(_mm256_extracti128_si256(l,1)));
        sums[3]=_mm256_add_epi32(sums[3],_mm256_cvtepi16_epi32(_mm256_extracti128_si256(h,1)));
    }
    for(int i=0;i<4;i++) _mm256_storeu_si256((V*)output+tile*4+i,sums[i]);
}
// Four rows in parallel, preserving rev-01 left-to-right FP64 addition.
static inline __m256d decode4(__m128i x){
    return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(x),16)));
}
static void head(int i) {
    const uint16_t *p=(const uint16_t*)matrix+10240*i;
    __m256d s=_mm256_setzero_pd();
    for(int j=0;j<2560;j+=4){
        __m128i ab=_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(p+j)),
                                      _mm_loadl_epi64((const __m128i*)(p+2560+j)));
        __m128i cd=_mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(p+5120+j)),
                                      _mm_loadl_epi64((const __m128i*)(p+7680+j)));
        __m128i lo=_mm_unpacklo_epi32(ab,cd), hi=_mm_unpackhi_epi32(ab,cd);
        s=_mm256_add_pd(s,_mm256_mul_pd(decode4(lo),_mm256_broadcast_sd(input+j)));
        s=_mm256_add_pd(s,_mm256_mul_pd(decode4(_mm_srli_si128(lo,8)),_mm256_broadcast_sd(input+j+1)));
        s=_mm256_add_pd(s,_mm256_mul_pd(decode4(hi),_mm256_broadcast_sd(input+j+2)));
        s=_mm256_add_pd(s,_mm256_mul_pd(decode4(_mm_srli_si128(hi,8)),_mm256_broadcast_sd(input+j+3)));
    }
    _mm256_storeu_pd((double*)output+i*4,s);
}
// All claims and completions use lock. Dispatcher also consumes work.
// A late worker simply takes work from the current generation.
static void consume(void) {
    while(cursor<end) {
        int begin=cursor;
        cursor+=grain;
        int limit=cursor>end?end:cursor;
        pthread_mutex_unlock(&lock);
        for(int i=begin;i<limit;i++){
            if(task==1) pack(i);
            else if(task==2) product(i);
            else head(i);
        }
        pthread_mutex_lock(&lock);
        remaining-=limit-begin;
        if(!remaining) pthread_cond_signal(&done);
    }
}
static void *worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&lock);
    while(!stop) {
        if(cursor>=end) pthread_cond_wait(&ready,&lock);
        else consume();
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}
int64_t pool(int64_t n) {
    if(n==0 && workers){
        pthread_mutex_lock(&lock);
        stop=1;
        pthread_cond_broadcast(&ready);
        pthread_mutex_unlock(&lock);
        for(int i=1;i<workers;i++) pthread_join(threads[i],NULL);
        workers=0;
        return 0;
    }
    if(n<1 || n>16 || workers) return -1;
    workers=(int)n;
    stop=0;
    for(int i=1;i<n;i++) if(pthread_create(&threads[i],NULL,worker,NULL)) _Exit(71);
    return n;
}
int64_t dispatch(int64_t op,int64_t w,int64_t x,int64_t y,int64_t r,int64_t n) {
    if(!workers || op<1 || op>3 || r<32 || r%32 || n%256 || n<256 || n>6912 ||
       (op==3?(r!=128256 || n!=2560):r>6912)) return -1;
    matrix=(const uint8_t*)w; output=(void*)y; input=(const double*)x;
    task=(int)op; rows=(int)r; cols=(int)n;
    if(op==2){
        const int8_t *q=(const int8_t*)x;
        for(int j=0;j<n/4;j++,q+=4){
            uint8_t lo[16],hi[16];
            for(int m=0;m<16;m++){
                int a=(m&1?q[0]:0)+(m&2?q[1]:0)+(m&4?q[2]:0)+(m&8?q[3]:0);
                lo[m]=(uint8_t)a; hi[m]=(uint8_t)((uint16_t)a>>8);
            }
            lut[j].low=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)lo));
            lut[j].high=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)hi));
        }
    }
    pthread_mutex_lock(&lock);
    end=remaining=op==3?rows/4:rows/32;
    cursor=0;
    grain=op==3?32:((end+workers*4-1)/(workers*4));
    pthread_cond_broadcast(&ready);
    consume();
    while(remaining) pthread_cond_wait(&done,&lock);
    pthread_mutex_unlock(&lock);
    return 0;
}
