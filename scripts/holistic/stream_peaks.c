// CPU reference for an unsigned 8-bit, seven-line raster input.
// The caller supplies a circular buffer and one bounded output array per frame.
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

typedef struct {
    uint32_t u, v;          // Q24.8, OpenPTV pixel centers i+0.5
    int16_t du, dv;         // centroid minus log peak, units of 1/256 pixel
    uint8_t peak, bg, area, flags;
} Target;
_Static_assert(sizeof(Target)==16, "target layout");

static int offset(int a, int p, int b, const float *lut) {
    float l=lut[a>0?a:0], r=lut[b>0?b:0], d=2*lut[p]-l-r;
    return d>0.05f ? (int)lrintf(128*(r-l)/d) : 0;
}

size_t peaks(const uint8_t *src, uint8_t *rows, int w, int first, int count, int floor_peak,
             int contrast, int wide, Target *out, size_t cap, const float *lut) {
    size_t n=0;
    for(int y=first;y<first+count;y++) {
        memcpy(rows+(y%7)*(size_t)w,src+(y-first)*(size_t)w,w);
        if(y<6) continue;
        const uint8_t *r[7];
        for(int k=0;k<7;k++) r[k]=rows+((y-6+k)%7)*(size_t)w;
        const uint8_t *m=r[3], *a=r[2], *b=r[4];
        for(int x=3;x<w-3;x++) {
            int p=m[x];
            if(p<floor_peak || p<=m[x-1] || p<m[x+1] ||
               p<=a[x-1] || p<=a[x] || p<=a[x+1] ||
               p<b[x-1] || p<b[x] || p<b[x+1]) continue;
            int bg=(r[0][x-3]+r[0][x+3]+r[6][x-3]+r[6][x+3]+2)/4;
            if(p-bg<contrast) continue;
            if(n>=cap) { n++; continue; }
            int sx=0,sy=0,sum=0,area=0;
            int radius=wide?3:2;
            for(int j=-radius;j<=radius;j++) for(int i=-radius;i<=radius;i++) {
                int z=r[j+3][x+i]-bg;
                if(z>0) { sx+=i*z; sy+=j*z; sum+=z; area+=(2*z>=p-bg); }
            }
            int u=offset(m[x-1]-bg,p-bg,m[x+1]-bg,lut);
            int v=offset(a[x]-bg,p-bg,b[x]-bg,lut);
            int du=(int)lrintf(256.f*sx/sum)-u, dv=(int)lrintf(256.f*sy/sum)-v;
            out[n++]=(Target){256u*x+128+u,256u*(y-3)+128+v,du,dv,p,bg,area,
                             (p==255) | ((du*du+dv*dv>16384)<<1) | ((p>=90)<<2)};
        }
    }
    return n;
}
