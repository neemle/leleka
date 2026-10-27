// Exact native-certified Q8_1 transport only; columns is closed640 or2560, T1..64.
__device__ __forceinline__ unsigned promote_half_bits(unsigned h) {
    unsigned sign=(h&0x8000u)<<16,e=(h>>10)&31u,m=h&1023u;
    if(e==0u){if(m==0u)return sign;unsigned ef=113u;while((m&1024u)==0u){m<<=1;--ef;}return sign|(ef<<23)|((m&1023u)<<13);}
    return sign|((e+112u)<<23)|(m<<13);
}
extern "C" __global__ void leleka_native_resident_d4(const unsigned char* source,unsigned* out,unsigned* status,unsigned columns,unsigned tokens) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if((columns!=640u&&columns!=2560u)||tokens==0u||tokens>64u){if(i==0u)atomicOr(status,1u);return;}
    unsigned padded=(columns+511u)/512u*512u, payload=padded/128u*tokens*36u;
    if(i>=payload+2304u)return;
    if(i>=payload){out[i]=0u;return;}
    unsigned lane=i%36u,row=(i/36u)%tokens,block=i/(36u*tokens),value=0u;
    if(lane<4u){
        unsigned native_block=block*4u+lane;
        if(native_block<columns/32u){
            unsigned base=(row*(columns/32u)+native_block)*36u;
            unsigned d=unsigned(source[base])|(unsigned(source[base+1u])<<8),s=unsigned(source[base+2u])|(unsigned(source[base+3u])<<8);
            if((d&0x7c00u)==0x7c00u||(s&0x7c00u)==0x7c00u){atomicOr(status,1u);out[i]=0u;return;}
            value=promote_half_bits(d);
        }
    }else{
        unsigned code=(lane-4u)*4u,native_block=block*4u+code/32u;
        if(native_block<columns/32u){unsigned base=(row*(columns/32u)+native_block)*36u+4u+code%32u;value=unsigned(source[base])|(unsigned(source[base+1u])<<8)|(unsigned(source[base+2u])<<16)|(unsigned(source[base+3u])<<24);}
    }
    out[i]=value;
}
