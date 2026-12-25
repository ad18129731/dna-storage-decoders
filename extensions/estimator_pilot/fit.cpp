// Convex optimization on a product of 128 four-component simplices.
// One bin = one output coordinate in a group of reads of equal length.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>
using namespace std;
using V = double __attribute__((ext_vector_type(4)));
using Word = array<V,128>;
static inline V v(double a){return (V)a;}
static inline V load(const double *a){V x;memcpy(&x,a,sizeof(x));return x;}
static inline double sum(V x){return (x[0]+x[2])+(x[1]+x[3]);}
static inline double smallest(V x){return min(min(x[0],x[1]),min(x[2],x[3]));}
static inline V project(V a){
    // Find the unique shift t for which sum(max(a-t,0))=1.
    V y=a;
    double shift=(sum(a)-1)/4;
    for(int k=0;k<4;k++){
        y=__builtin_elementwise_max(a-v(shift),v(0));
        double err=sum(y)-1;
        if(err<1e-14)break;
        int active=(y[0]>0)+(y[1]>0)+(y[2]>0)+(y[3]>0);
        shift+=err/active;
    }
    return y;
}
struct Model{
    int bins; bool ml;
    const double *W;
    V S[4];  // columns of p_sub, i.e. one vector for each written base
    vector<int> first,last;
    vector<V> count,weight,observed,p,logp;
    double total=0;
    Model(int m,int method,const double *A,const double *counts,const double *sub,const double *pilot):
        bins(m),ml(method==1),W(A),first(m),last(m),count(m),weight(m),observed(m),p(m),logp(m){
        for(int k=0;k<4;k++)S[k]=load(sub+4*k);
        for(int j=0;j<m;j++){
            const double *w=W+128*j;
            int l=0,h=128;
            while(l<h && w[l]==0)l++;
            while(h>l && w[h-1]==0)h--;
            first[j]=l;last[j]=h;
            count[j]=load(counts+4*j);
            double depth=sum(count[j]);total+=depth;
            observed[j]=count[j]/v(depth);
            if(!ml)weight[j]=v(depth)/load(pilot+4*j);
        }
    }
    double eval(const Word &x,Word &grad){
        Word recipe,g{};
        for(int i=0;i<128;i++)
            recipe[i]=v(x[i][0])*S[0]+v(x[i][1])*S[1]+v(x[i][2])*S[2]+v(x[i][3])*S[3];
        for(int j=0;j<bins;j++){
            V u=v(0);
            for(int i=first[j];i<last[j];i++)u+=v(W[128*j+i])*recipe[i];
            p[j]=__builtin_elementwise_max(u,v(1e-30));
        }
        if(ml){int n=4*bins;vvlog((double*)logp.data(),(double*)p.data(),&n);}
        V f=v(0);
        for(int j=0;j<bins;j++){
            V residual;
            if(ml){
                f-=count[j]*logp[j];
                residual=-count[j]/p[j];
            }else{
                V difference=p[j]-observed[j];
                residual=difference*weight[j];
                f+=v(.5)*residual*difference;
            }
            for(int i=first[j];i<last[j];i++)g[i]+=v(W[128*j+i])*residual;
        }
        for(int i=0;i<128;i++)
            grad[i]=V{sum(g[i]*S[0]),sum(g[i]*S[1]),sum(g[i]*S[2]),sum(g[i]*S[3])};
        return sum(f);
    }
};
// Projected accelerated gradient with backtracking, adaptive restarts,
// and a Frank-Wolfe gap bounding the objective error per observed base.
extern "C" int fit(int m,int method,const double *A,const double *counts,
                   const double *sub,const double *pilot,double *result,
                   double *stats,int limit,double tol){
    Model model(m,method,A,counts,sub,pilot);
    Word x,y,g,trial,gt;
    x.fill(v(.25)); y=x;
    double t=1, L=8*model.total/128;
    int iter=0;
    while(iter<limit){
        iter++;
        double fy=model.eval(y,g);
        if(iter==1)stats[0]=fy;
        else if(fy>stats[1]+.25){
            y=x;t=1;fy=model.eval(y,g);
        }
        if(iter%8==0)L*=.8;
        double ft=0;
        for(int back=0;;back++){
            if(back>140)return -1;
            double linear=0,sq=0;
            for(int i=0;i<128;i++){
                trial[i]=project(y[i]-g[i]/v(L));
                V d=trial[i]-y[i];
                linear+=sum(g[i]*d); sq+=sum(d*d);
            }
            ft=model.eval(trial,gt);
            if(isfinite(ft) && ft<=fy+linear+.5*L*sq+1e-10)break;
            L*=2;
        }
        double gap=0,restart=0;
        for(int i=0;i<128;i++){
            gap+=sum(gt[i]*trial[i])-smallest(gt[i]);
            restart+=sum((y[i]-trial[i])*(trial[i]-x[i]));
        }
        stats[1]=ft;stats[2]=gap/model.total;
        if(stats[2]<=tol || iter==limit){
            memcpy(result,trial.data(),128*sizeof(V));
            return iter;
        }
        double tnew=.5*(1+sqrt(1+4*t*t));
        double beta=(t-1)/tnew;
        if(restart>0){beta=0;tnew=1;}
        for(int i=0;i<128;i++){
            V extrap=trial[i]+v(beta)*(trial[i]-x[i]);
            // At a simplex boundary, avoid extrapolating to zero probability.
            y[i]=smallest(extrap)<0 ? project(extrap) : extrap;
        }
        x=trial;t=tnew;
    }
    return -1;
}
