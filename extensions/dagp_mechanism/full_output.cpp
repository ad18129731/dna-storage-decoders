// CH-1, n=128, r=100, 256-symbol w41. No fast-math or reduced precision.
#include <Accelerate/Accelerate.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
using namespace std;

using V = double __attribute__((ext_vector_type(4)));
using Z = double __attribute__((ext_vector_type(8)));
inline Z log8(Z a){Z b; int n=8; vvlog((double*)&b,(double*)&a,&n); return b;}
inline Z load8(const double *p){Z a; memcpy(&a,p,sizeof(a));return a;}
inline V load4(const double *p){V a; memcpy(&a,p,sizeof(a));return a;}
inline void store8(double *p,Z a){memcpy(p,&a,sizeof(a));}
inline double reduce8(Z a){return ((a[0]+a[4])+(a[2]+a[6]))+((a[1]+a[5])+(a[3]+a[7]));}
constexpr int R=100, Q=256, N=128, D=32;

inline V v(double x){return (V)x;}
inline Z z(double x){return (Z)x;}
inline double sum4(V a){return (a[0]+a[2])+(a[1]+a[3]);}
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
                theta[j/8][b]=load8(t[b]);
                weighted[j/8][b]=load8(u[b]);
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
        V t=V{reduce8(a[r][0]),reduce8(a[r][1]),
                           reduce8(a[r][2]),reduce8(a[r][3])};
        out[r]=peak(t)>0?t*v(1/peak(t)):t;
    }
}
struct Emission {V stay,up;};
static void output(const Recipes &tab,V *x,double *gamma){
    alignas(64) double ll[256];
    for(int j=0;j<(tab.k+7)/8;j++){
        Z score=z(0);
        for(int r=0;r<R;r++)score+=log8(project(x[r],tab.theta[j]));
        store8(ll+8*j,score);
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
    for(int b=0;b<4;b++)base[b]=load4(sub+4*b);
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
        if(pass){
            Recipes emit;
            double uniform[Q];
            std::fill(uniform, uniform+Q, 1.0/Q);
            emit.load(uniform,T);
            output(emit,evidence,gamma+i*Q);
        }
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

    for(int k=1;k<8;k*=2)
        for(int j=0;j<256;j+=2*k)
            for(int i=j;i<j+k;i++){
                double x=a[i],y=a[i+k];
                a[i]=x+y; a[i+k]=x-y;
            }
    for(int k=8;k<256;k*=2)
        for(int j=0;j<256;j+=2*k)
            for(int i=j;i<j+k;i+=8){
                Z x=load8(a+i),y=load8(a+i+k);
                store8(a+i,x+y);
                store8(a+i+k,x-y);
            }
}
static inline void normalize(double *a){
    Z total=z(0);
    for(int i=0;i<Q;i+=8)total+=load8(a+i);
    Z factor=z(1/reduce8(total));
    for(int i=0;i<Q;i+=8)store8(a+i,load8(a+i)*factor);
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
