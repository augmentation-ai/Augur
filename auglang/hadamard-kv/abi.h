#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
#define AUG_ASSERT static_assert
#define AUG_ALIGN alignof
extern "C" {
#else
#define AUG_ASSERT _Static_assert
#define AUG_ALIGN _Alignof
#endif
#ifndef AUG_ABI_V1
#define AUG_ABI_V1 1
enum { AUG_OK=0, AUG_INVALID=1, AUG_OVERFLOW=2, AUG_DIV_ZERO=3, AUG_BOUNDS=4, AUG_ASSERTION=5 };
typedef struct { const uint8_t *data; uint64_t len; } AugSlice;
AUG_ASSERT(sizeof(AugSlice)==16 && AUG_ALIGN(AugSlice)==8 && offsetof(AugSlice,len)==8 && sizeof(void*)==8, "64-bit ABI required");
#endif
#ifndef AUG_VIEWS_V1
#define AUG_VIEWS_V1
/* All spans borrow live caller memory. No sentinel or terminator is read. */
static inline int aug_span_ok(AugSlice s) {
    return s.len <= INT64_MAX && (!s.len || s.data);
}
static inline int32_t aug_view_slice(AugSlice s,int64_t start,int64_t n,AugSlice *out) {
    if (!out || !aug_span_ok(s)) return AUG_INVALID;
    if ((uint64_t)start>s.len || (uint64_t)n>s.len-(uint64_t)start) return AUG_BOUNDS;
    out->data = start ? s.data+start : s.data;
    out->len = (uint64_t)n;
    return AUG_OK;
}
static inline int32_t aug_view_starts_with(AugSlice s,AugSlice p,uint8_t *out) {
    if (!out || !aug_span_ok(s) || !aug_span_ok(p)) return AUG_INVALID;
    uint8_t equal=(p.len<=s.len);
    for (uint64_t i=0;equal && i<p.len;++i) equal=(s.data[i]==p.data[i]);
    *out=equal;
    return AUG_OK;
}
static inline int32_t aug_view_equal(AugSlice s,AugSlice p,uint8_t *out) {
    int32_t rc=aug_view_starts_with(s,p,out);
    if (!rc && s.len!=p.len) *out=0;
    return rc;
}
static inline int32_t aug_view_magnitude(AugSlice s,int64_t radix,uint64_t limit,uint64_t *out) {
    if (!out || !aug_span_ok(s) || !s.len || (radix!=10 && radix!=16)) return AUG_INVALID;
    uint64_t n=0,base=(uint64_t)radix;
    for (uint64_t i=0;i<s.len;++i) {
        uint8_t c=s.data[i];
        uint64_t d=(c>='0' && c<='9') ? c-'0' :
            (c>='a' && c<='f') ? c-'a'+10 : (c>='A' && c<='F') ? c-'A'+10 : 16;
        if (d>=base) return AUG_INVALID;
        if (d>limit || n>(limit-d)/base) return AUG_OVERFLOW;
        n=n*base+d;
    }
    *out=n;
    return AUG_OK;
}
static inline int32_t aug_view_u64(AugSlice s,int64_t radix,uint64_t *out) {
    return aug_view_magnitude(s,radix,UINT64_MAX,out);
}
static inline int32_t aug_view_i64(AugSlice s,int64_t radix,int64_t *out) {
    if (!out || !aug_span_ok(s) || !s.len) return AUG_INVALID;
    int neg=s.data[0]=='-';
    if (neg) { ++s.data; --s.len; }
    uint64_t n;
    int32_t rc=aug_view_magnitude(s,radix,(uint64_t)INT64_MAX+neg,&n);
    if (rc) return rc;
    *out=n>(uint64_t)INT64_MAX ? INT64_MIN : neg ? -(int64_t)n : (int64_t)n;
    return AUG_OK;
}
/* Zero-based lines. Accept LF, CRLF and an unterminated final line. */
static inline int32_t aug_view_line(AugSlice s,int64_t index,AugSlice *out) {
    if (!out || !aug_span_ok(s) || index<0) return AUG_INVALID;
    for (uint64_t i=0;i<s.len;) {
        uint64_t start=i;
        while (i<s.len && s.data[i]!=10) ++i;
        uint64_t end=i;
        if (i<s.len && i>start && s.data[i-1]==13) --end;
        if (!index--) return aug_view_slice(s,(int64_t)start,(int64_t)(end-start),out);
        ++i;
    }
    return AUG_BOUNDS;
}
static inline uint8_t aug_ascii_lower(uint8_t c) {
    return c>='A' && c<='Z' ? (uint8_t)(c+32) : c;
}
/* Scan a header section, stopping at its first empty line. Reject repeats. */
static inline int32_t aug_view_header(AugSlice s,AugSlice key,AugSlice *out) {
    if (!out || !aug_span_ok(s) || !aug_span_ok(key) || !key.len) return AUG_INVALID;
    AugSlice found={0,0};
    for (uint64_t i=0;i<s.len;) {
        uint64_t start=i;
        while (i<s.len && s.data[i]!=10) ++i;
        uint64_t end=i;
        if (i<s.len && i>start && s.data[i-1]==13) --end;
        ++i;
        if (end==start) break;
        for (uint64_t j=start;j<end;++j)
            if ((s.data[j]<32 && s.data[j]!=9) || s.data[j]==127) return AUG_INVALID;
        if (end-start<=key.len || s.data[start+key.len]!=':') continue;
        uint64_t k=0;
        while (k<key.len && aug_ascii_lower(s.data[start+k])==aug_ascii_lower(key.data[k])) ++k;
        if (k!=key.len) continue;
        if (found.data) return AUG_INVALID;
        start+=k+1;
        while (start<end && (s.data[start]==32 || s.data[start]==9)) ++start;
        while (start<end && (s.data[end-1]==32 || s.data[end-1]==9)) --end;
        found.data=s.data+start;
        found.len=end-start;
    }
    if (!found.data) return AUG_BOUNDS;
    *out=found;
    return AUG_OK;
}
/* Parse a complete satisfied Content-Range. part = first, last or total. */
static inline int32_t aug_view_range(AugSlice s,int64_t part,uint64_t *out) {
    if (!out || !aug_span_ok(s) || (uint64_t)part>2 || s.len<11) return AUG_INVALID;
    if (s.data[0]!='b'||s.data[1]!='y'||s.data[2]!='t'||s.data[3]!='e'||s.data[4]!='s'||s.data[5]!=' ') return AUG_INVALID;
    uint64_t n[3],pos=6;
    for (int i=0;i<3;++i) {
        uint64_t start=pos;
        while (pos<s.len && s.data[pos]>='0' && s.data[pos]<='9') ++pos;
        AugSlice field={s.data+start,pos-start};
        int32_t rc=aug_view_u64(field,10,&n[i]);
        if (rc) return rc;
        if (i<2 && (pos==s.len || s.data[pos++]!=(i ? '/' : '-'))) return AUG_INVALID;
    }
    if (pos!=s.len || n[0]>n[1] || n[1]>=n[2]) return AUG_INVALID;
    *out=n[part];
    return AUG_OK;
}
static inline int32_t aug_write_byte(uint8_t *data,uint64_t len,int64_t index,int64_t value) {
    if (!data || len>INT64_MAX || (uint64_t)value>255) return AUG_INVALID;
    if ((uint64_t)index>=len) return AUG_BOUNDS;
    data[index]=(uint8_t)value;
    return AUG_OK;
}
#endif
int32_t aug_tern(int64_t p0, int64_t p1, int64_t *out);
int32_t aug_q2(int64_t p0, int64_t p1, int64_t *out);
int32_t aug_decode2(int64_t p0, int64_t p1, int64_t *out);
int32_t aug_corrected(int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t *out);
int32_t aug_had16(int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t p4, int64_t p5, int64_t p6, int64_t p7, int64_t p8, int64_t p9, int64_t p10, int64_t p11, int64_t p12, int64_t p13, int64_t p14, int64_t p15, int64_t p16, int64_t *out);
int32_t aug_dot2(int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t p4, int64_t p5, int64_t p6, int64_t p7, int64_t p8, int64_t p9, int64_t p10, int64_t p11, int64_t p12, int64_t p13, int64_t p14, int64_t p15, int64_t p16, int64_t *out);
#ifdef __cplusplus
}
#endif
#undef AUG_ASSERT
#undef AUG_ALIGN
