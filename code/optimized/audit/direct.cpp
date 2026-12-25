// Audit-only implementation. Sum over every coefficient-weighted symbol
// pair in GF(256), with no transform, log tables or prefix/suffix products.
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
constexpr int q=256;
int mul(int x,int y){
    int b=0;
    while(y){
        if(y&1)b^=x;
        x<<=1;
        if(x&256)x^=0x11d;
        y>>=1;
    }
    return b;
}
extern "C" void direct(const int *var,const int *check,const int *coef,
        const double *vc,double *cv,int E,int M){
    vector<vector<int>> edges(M);
    for(int j=0;j<E;j++)edges[check[j]].push_back(j);
    for(auto &list:edges)
        for(int target:list){
            double dist[q]={1.};
            for(int source:list)if(source!=target){
                double p[q],next[q]={};
                for(int x=0;x<q;x++)p[mul(x,coef[source])]=vc[q*source+x];
                for(int x=0;x<q;x++)if(dist[x]>0)
                    for(int y=0;y<q;y++)next[x^y]+=dist[x]*p[y];
                copy(next,next+q,dist);
            }
            for(int x=0;x<q;x++)cv[target*q+x]=dist[mul(x,coef[target])];
        }
}
