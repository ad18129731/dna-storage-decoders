// CH-1, n=128, r=100, 256-symbol w41. No fast-math or reduced precision.
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
using namespace std;
using V = __m256d;
using Z = __m512d;
extern "C" Z _ZGVeN8v_log(Z);
constexpr int R=100, Q=256, N=128, D=32;
inline V v(double x){return _mm256_set1_pd(x);}
inline Z z(double x){return _mm512_set1_pd(x);}
inline double sum4(V a){
    auto b=_mm_add_pd(_mm256_castpd256_pd128(a),_mm256_extractf128_pd(a,1));
    return b[0]+b[1];
}
inline double peak(V a){return max(max(a[0],a[1]),max(a[2],a[3]));}
struct Recipes {
    int k,idx[Q];
    Z theta[32][4],weighted[32][4];
    void load(const double *p,const double *T){
        k=0;
        for(int x=0;x<Q;x++) if(p[x]>0)idx[k++]=x;
        for(int j=0;j<k;j+=8){
            alignas(64) double t[4][8],u[4][8];
            for(int h=0;h<8;h++){
                int x=idx[j+h<k?j+h:0];
                for(int b=0;b<4;b++){
                    t[b][h]=T[4*x+b];
                    u[b][h]=j+h<k?p[x]*t[b][h]:0;
                }
            }
            for(int b=0;b<4;b++){
                theta[j/8][b]=_mm512_load_pd(t[b]);
                weighted[j/8][b]=_mm512_load_pd(u[b]);
            }
        }
    }
};
inline Z project(V x,const Z *t){
    return z(x[0])*t[0]+z(x[1])*t[1]+z(x[2])*t[2]+z(x[3])*t[3];
}
// Tile 16 recipes at once. Prefix and suffix exclude the current read,
// including when its probability is zero. All scratch stays in cache.
static void combine(const Recipes &tab,V *x,V *out){
    Z a[R][4]{},prod[R][2],pre[R][2];
    int count=(tab.k+7)/8;
    for(int j=0;j<count;j+=2){
        Z p0=z(1),p1=z(1);
        for(int r=0;r<R;r++){
            pre[r][0]=p0;pre[r][1]=p1;
            Z a0=project(x[r],tab.theta[j]);
            Z a1=j+1<count?project(x[r],tab.theta[j+1]):z(1);
            prod[r][0]=a0;prod[r][1]=a1;
            p0*=a0;p1*=a1;
        }
        p0=p1=z(1);
        for(int r=R-1;r>=0;r--){
            Z b0=p0*pre[r][0], b1=p1*pre[r][1];
            p0*=prod[r][0];p1*=prod[r][1];
            for(int b=0;b<4;b++){
                a[r][b]+=b0*tab.weighted[j][b];
                if(j+1<count)a[r][b]+=b1*tab.weighted[j+1][b];
            }
        }
    }
    for(int r=0;r<R;r++){
        V t=_mm256_setr_pd(_mm512_reduce_add_pd(a[r][0]),_mm512_reduce_add_pd(a[r][1]),
                           _mm512_reduce_add_pd(a[r][2]),_mm512_reduce_add_pd(a[r][3]));
        out[r]=peak(t)>0?t*v(1/peak(t)):t;
    }
}
struct Emission {V stay,up;};
static void output(const Recipes &tab,V *x,double *gamma){
    alignas(64) double ll[256];
    for(int j=0;j<(tab.k+7)/8;j++){
        Z score=z(0);
        for(int r=0;r<R;r++)score+=_ZGVeN8v_log(project(x[r],tab.theta[j]));
        _mm512_store_pd(ll+8*j,score);
    }
    double h=*max_element(ll,ll+tab.k),s=0;
    for(int j=0;j<tab.k;j++){ll[j]=exp(ll[j]-h);s+=ll[j];}
    for(int j=0;j<tab.k;j++)gamma[tab.idx[j]]=ll[j]/s;
}
extern "C" void app(const int *y,const int *len,const double *T,const double *p,
                    const double *sub,int lo,int hi,double pi,double pd,double *gamma){
    int nd=hi-lo+1;
    using Row=double[D];
    using State=Row[R];
    auto f=new State[N+1]();
    State back{},next{};
    V base[5]{},x[R],L[R];
    for(int b=0;b<4;b++)base[b]=_mm256_loadu_pd(sub+4*b);
    Emission e[R][D];
    Emission lut[3][5][5];
    for(int t=0;t<3;t++)for(int u=0;u<5;u++)for(int w=0;w<5;w++)
        lut[t][u][w]={v(1-(t==2?0:pi)-(t==1?0:pd))*base[u],
                       v(t==2?0:pi)*base[u]*base[w]};
    int obs[R][N+D+2];
    for(int r=0;r<R;r++){
        f[0][r][1-lo]=1;back[r][len[r]-N-lo+1]=1;
        for(int j=0;j<=N+nd;j++)obs[r][j]=j+lo>=0 && j+lo<len[r]?y[r*(N+D)+j+lo]:4;
    }
    for(int pass=0;pass<2;pass++)for(int step=0;step<N;step++){
        int i=pass?N-1-step:step;
        Recipes tab;
        tab.load(p+i*Q,T);
        V evidence[R];
        for(int r=0;r<R;r++){
            auto b=back[r],a=f[i][r];
            V mx=v(0),ins=v(0),joint=v(0);
            double del=0;
            for(int d=1;d<=nd;d++){
                int j=i+d-1;
                auto w=lut[d==1?1:d==nd?2:0][obs[r][j]][obs[r][j+1]];
                e[r][d]=w;
                double drop=d==1?0:pd;
                if(!pass)mx+=v(a[d])*(w.stay+w.up+v(drop));
                else{
                    V stay=w.stay*v(b[d]),up=w.up*v(b[d+1]);
                    double down=b[d-1]*drop;
                    mx+=stay;ins+=up;del+=down;
                    joint+=v(a[d])*(stay+up+v(down));
                }
            }
            if(pass){
                mx+=ins+v(del);
                evidence[r]=peak(joint)>0?joint*v(1/peak(joint)):v(1);
            }
            x[r]=peak(mx)>0?mx*v(1/peak(mx)):v(1);
        }
        if(pass)output(tab,evidence,gamma+i*Q);
        combine(tab,x,L);
        for(int r=0;r<R;r++){
            auto a=pass?back[r]:f[i][r], b=pass?next[r]:f[i+1][r];
            double down=pd*sum4(L[r]),total=0;
            for(int d=1;d<=nd;d++){
                double stay=sum4(e[r][d].stay*L[r]),up=sum4(e[r][d].up*L[r]);
                if(pass)b[d]=a[d]*stay+a[d+1]*up+a[d-1]*down;
                else{
                    b[d]+=a[d]*stay;
                    b[d+1]=a[d]*up;
                    if(d>1)b[d-1]+=a[d]*down;
                }
            }
            for(int d=1;d<=nd;d++)total+=b[d];
            auto dest=pass?back[r]:b;
            double inv=total>0?1/total:1;
            for(int d=1;d<=nd;d++)dest[d]=b[d]*inv;
        }
    }
    delete[] f;
}

// Same 256-point Sylvester Hadamard transform as the dense reference.
// Three butterfly levels stay in registers, five run across vectors.
inline void hadamard(double *a){
    for(int i=0;i<256;i+=8){
        Z t=_mm512_load_pd(a+i);
        Z b=_mm512_permute_pd(t,0x55);
        t=_mm512_mask_sub_pd(t+b,0xaa,b,t);
        b=_mm512_permutex_pd(t,0x4e);
        t=_mm512_mask_sub_pd(t+b,0xcc,b,t);
        b=_mm512_shuffle_f64x2(t,t,0x4e);
        _mm512_store_pd(a+i,_mm512_mask_sub_pd(t+b,0xf0,b,t));
    }
    for(int k=8;k<256;k*=2)
        for(int j=0;j<256;j+=2*k)
            for(int i=j;i<j+k;i+=8){
                Z x=_mm512_load_pd(a+i),y=_mm512_load_pd(a+i+k);
                _mm512_store_pd(a+i,x+y);
                _mm512_store_pd(a+i+k,x-y);
            }
}
static inline void normalize(double *a){
    Z total=z(0);
    for(int i=0;i<Q;i+=8)total+=_mm512_loadu_pd(a+i);
    Z factor=z(1/_mm512_reduce_add_pd(total));
    for(int i=0;i<Q;i+=8)_mm512_storeu_pd(a+i,_mm512_loadu_pd(a+i)*factor);
}
constexpr int VAR=2048,E=4096,C=768;
struct alignas(64) Vec {double a[Q];};
extern "C" int ldpc(const double *gamma,const int *edges,int dc,const int *perm,
                    int *guess,double *ext,int limit){
    auto cv=new Vec[E];
    auto next=new Vec[E];
    auto g=new Vec[VAR];
    for(int j=0;j<VAR;j++){
        for(int k=0;k<Q;k++)g[j].a[k]=max(1.e-12,gamma[j*Q+k]);
        normalize(g[j].a);
    }
    for(int j=0;j<E;j++)fill(cv[j].a,cv[j].a+Q,1./Q);
    int used=0;
    for(int it=1;it<=limit;it++){
        for(int c=0;c<C;c++){
            const int *es=edges+c*dc;
            int n=dc;
            while(es[n-1]==E)--n;
            Vec rows[8],prefix[8],suffix,buf;
            for(int j=0;j<n;j++){
                int e=es[j];
                const int *idx=perm+e*Q;
                // Variable degree two, so the other incoming edge is e xor 1.
                for(int k=0;k<Q;k++)buf.a[k]=g[e/2].a[k]*cv[e^1].a[k];
                normalize(buf.a);
                for(int k=0;k<Q;k++)rows[j].a[idx[k]]=buf.a[k];
                hadamard(rows[j].a);
            }
            prefix[1]=rows[0];
            for(int j=2;j<n;j++)for(int k=0;k<Q;k++)
                prefix[j].a[k]=prefix[j-1].a[k]*rows[j-1].a[k];
            fill(suffix.a,suffix.a+Q,1.);
            for(int j=n-1;j>=0;j--){
                int e=es[j];
                const int *idx=perm+e*Q;
                if(j)for(int k=0;k<Q;k++)buf.a[k]=prefix[j].a[k]*suffix.a[k];
                else buf=suffix;
                for(int k=0;k<Q;k++)suffix.a[k]*=rows[j].a[k];
                hadamard(buf.a);
                for(int k=0;k<Q;k++)next[e].a[k]=max(1.e-13,buf.a[idx[k]]/Q);
                normalize(next[e].a);
            }
        }
        swap(cv,next);
        for(int j=0;j<VAR;j++){
            double best=-1; int ix=0;
            for(int k=0;k<Q;k++){
                double w=g[j].a[k]*cv[2*j].a[k]*cv[2*j+1].a[k];
                if(w>best){best=w;ix=k;}
            }
            guess[j]=ix;
        }
        bool ok=true;
        for(int c=0;c<C && ok;c++){
            int check=0;
            for(int j=0;j<dc;j++){
                int e=edges[c*dc+j];
                if(e!=E)check^=perm[e*Q+guess[e/2]];
            }
            if(check)ok=false;
        }
        used=it;
        if(ok)break;
    }
    for(int j=0;j<VAR;j++){
        for(int k=0;k<Q;k++)ext[j*Q+k]=cv[2*j].a[k]*cv[2*j+1].a[k];
        normalize(ext+j*Q);
    }
    delete[] cv;delete[] next;delete[] g;
    return used;
}
