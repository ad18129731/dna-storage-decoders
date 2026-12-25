// Form the weighted normal equations from compact origin rows.
// Four channels are accumulated together. The system is 128x128, and
// only a narrow band is populated because channel drift is bounded.
#include <cmath>
#include <cstring>
#include <algorithm>
using V=double __attribute__((ext_vector_type(4)));
constexpr int N=128;
inline V read4(const double* src){V v; std::memcpy(&v,src,sizeof(v));return v;}
inline V all(double x){return (V)x;}
inline double sum(V v){return (v[0]+v[1])+(v[2]+v[3]);}
struct Row{int start,count;};
extern "C" int normal(int m, int channels, const int* intervals,
                     const double* weights, int width, const double* hist,
                     const double* center,double* G,double* B){
    if((channels!=1 && channels!=4) || width<1 || width>32 || m<=0)return 1;
    V pilot[N],rhs[N]{},b=read4(center);
    for(auto &v:pilot)v=b;
    // Same one-mean-recipe pilot as the original iterative GLS.
    for(int j=0;j<m;j++){
        int l=intervals[2*j], n=intervals[2*j+1];
        if(l<0 || n<1 || n>width || l+n>N)return 2;
        V c=read4(hist+4*j);
        for(int k=0;k<n;k++)pilot[l+k]+=all(weights[j*width+k])*c;
    }
    for(auto &v:pilot)v/=all(sum(v));
    V grams[N][32]{};
    double gram[N][32]{};
    for(int j=0;j<m;j++){
        int l=intervals[2*j], n=intervals[2*j+1];
        const double *a=weights+j*width;
        V c=read4(hist+4*j),p=all(0);
        double depth=sum(c);
        for(int k=0;k<n;k++)p+=all(a[k])*pilot[l+k];
        // Constant factors put the two penalties on a common scale
        // at the uniform pilot. depth*(C/depth - b) = C - depth*b.
        V scale=channels==4 ? all(.25)/p : all(.75/(1-sum(p*p)+1e-8));
        V obs=scale*(c-all(depth)*b);
        for(int k=0;k<n;k++){
            rhs[l+k]+=all(a[k])*obs;
            if(channels==1){
                double w=depth*a[k]*scale[0];
                for(int h=k;h<n;h++)gram[l+k][h-k]+=w*a[h];
            }else{
                V w=all(depth*a[k])*scale;
                for(int h=k;h<n;h++)grams[l+k][h-k]+=w*all(a[h]);
            }
        }
    }
    for(int i=0;i<N;i++){
        for(int c=0;c<4;c++)B[4*i+c]=rhs[i][c];
        for(int k=0;k<std::min(width,N-i);k++){
            for(int c=0;c<channels;c++){
                double x=channels==1?gram[i][k]:grams[i][k][c];
                G[c*N*N+i*N+i+k]=G[c*N*N+(i+k)*N+i]=x;
            }
        }
    }
    return 0;
}
