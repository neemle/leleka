#include "kar_expert_miss.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* error) { if(!ok)throw std::runtime_error(error); }
}
int main(int argc,char** argv) try {
    require(argc==2,"expected model-free archive path");
    std::string error;
    strata::kar::ExpertMiss miss;
    require(!miss.open(argv[1],2,2,64,32,1,error),"missing layer accepted");
    require(!miss.open(argv[1],1,2,64,32,2,error),"unavailable level accepted");
    require(miss.open(argv[1],1,2,64,32,1,error),error.c_str());
    constexpr int H=64,K=2,T=8;
    std::vector<float> x(T*H),out(T*K*H,123.0f);
    std::vector<int32_t> ids(T*K),kind(T*K,-1);
    for(int t=0;t<T;++t) {
        for(int c=0;c<H;++c)x[t*H+c]=(t+1)/64.0f;
        ids[t*K]=t%2;ids[t*K+1]=1-t%2;
    }
    // Existing VRAM/PCIe/remote rows belong to their original producers.
    kind[1]=0;kind[4]=1;kind[9]=2;
    require(miss.compute(0,x.data(),ids.data(),T,K,kind.data(),out.data(),error),error.c_str());
    require(miss.computed()==T*K-3,"incorrect computed count");
    for(int i=0;i<T*K;++i)for(int c=0;c<H;++c) {
        if(i==1 || i==4 || i==9) {require(out[i*H+c]==123,"foreign row overwritten");continue;}
        const double sign=ids[i]==0?1.0:-1.0;
        const double g=sign*(i/K+1)/32.0;
        const double expected=sign*(g/(1+std::exp(-g)))*g;
        require(kind[i]==3 && std::abs(out[i*H+c]-expected)<1e-6,"scatter/multiply mismatch");
    }
    const auto saved=out;
    require(miss.compute(0,x.data(),ids.data(),T,K,kind.data(),out.data(),error),error.c_str());
    require(out==saved && miss.computed()==T*K-3,"completed rows recomputed");
    ids[0]=2;
    require(!miss.compute(0,x.data(),ids.data(),T,K,kind.data(),out.data(),error),"invalid expert accepted");
    require(out==saved,"rejected dispatch modified output");
    require(!miss.compute(1,x.data(),ids.data(),T,K,kind.data(),out.data(),error),"invalid layer accepted");
    std::puts("PASS: routed KAR misses, grouped eight-token scatter, foreign/completed rows preserved, invalid dispatch rejected; tolerance 1e-6");
    return 0;
} catch(const std::exception& e) {std::fprintf(stderr,"KAR miss test: %s\n",e.what());return 1;}
