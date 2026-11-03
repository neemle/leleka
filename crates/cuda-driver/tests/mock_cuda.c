/* Synthetic CPU-only CUDA Driver ABI fixture. No NVIDIA headers/devices/library. */
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void *CUcontext;
typedef uint64_t CUdeviceptr;
typedef int CUresult;
static CUcontext current=(void *)(uintptr_t)0x11;
static CUcontext stack[64];
static size_t depth;
static CUcontext contexts[16];
static size_t next_context;
static int context_live(CUcontext ctx){for(size_t i=0;i<16;i++)if(contexts[i]==ctx&&ctx)return 1;return 0;}
static int live_context;
static unsigned failed_mask;
static struct {void *raw,*ptr;size_t size;CUcontext owner;} buffers[16];
static struct {void *handle,*function;CUcontext owner;int matvec;} modules[16];
static size_t next_module;
static void **pending_args;
static uint64_t pending_values[3];
static uint32_t pending_n,pending_columns;
static int pending_matvec;
static CUcontext pending_owner;
static const void *pending_host;
static void *pending_device;
static size_t pending_bytes;
static void *pending_destination;
static unsigned calls[16];
static const char *names[]={"init","version","device","create","destroy","push","pop","sync","alloc","free","htod","dtoh","load","lookup","unload","launch"};
static size_t charged(void) {size_t result=0;for(size_t i=0;i<16;i++)result+=buffers[i].size;return result;}
static void trace(const char *stage,int code,size_t bytes) {
    const char *path=getenv("MOCK_CUDA_TRACE");if(!path)abort();
    FILE *f=fopen(path,"a");if(!f)abort();
    fprintf(f,"%s %d %lu %zu %d %zu %zu\n",stage,code,(unsigned long)(uintptr_t)current,depth,live_context,charged(),bytes);
    fclose(f);
}
static int fault(int op) {
    calls[op]++;
    const char *value=getenv("MOCK_CUDA_FAIL");
    if(!value||(failed_mask&(1u<<op)))return 0;
    char requested[128],expected[64];snprintf(requested,sizeof(requested),"%s",value);
    snprintf(expected,sizeof(expected),"%s:%u",names[op],calls[op]);
    for(char *token=strtok(requested,",");token;token=strtok(NULL,",")) {
        if(strcmp(token,names[op])==0||strcmp(token,expected)==0) {
            failed_mask|=1u<<op;trace(names[op],700,0);return 700;
        }
    }
    return 0;
}
static void check_canary(size_t i) {
    unsigned char *raw=buffers[i].raw;
    if(!raw)return;
    for(size_t j=0;j<8;j++)if(raw[j]!=0xa5||raw[8+buffers[i].size+j]!=0xa5){trace("canary",1,i);abort();}
}
static void compute_pending_kernel(void) {
    float *a=(float *)(uintptr_t)pending_values[0];
    float *b=(float *)(uintptr_t)pending_values[1],*out=(float *)(uintptr_t)pending_values[2];
    if(pending_matvec){
        /* Volatile rounds each operation to binary32. Build flags forbid
           contraction/reassociation; this fixture never interprets PTX. */
        for(uint64_t r=0;r<pending_n;r++){
            volatile float sum=0.0f;
            for(uint64_t c=0;c<pending_columns;c++){
                volatile float product=a[r*pending_columns+c]*b[c];
                sum=sum+product;
            }
            out[r]=sum;
        }
        trace("pending_matvec",0,pending_columns);
    } else for(uint32_t i=0;i<pending_n;i++)out[i]=a[i]+b[i];
}
static void complete_pending(void) {
    if(pending_args){
        for(size_t i=0;i<3;i++)if(*(uint64_t *)pending_args[i]!=pending_values[i])abort();
        if(*(uint32_t *)pending_args[3]!=pending_n)abort();
        if(pending_matvec&&*(uint32_t *)pending_args[4]!=pending_columns)abort();
        compute_pending_kernel();
        trace("pending_launch",0,pending_n);
        pending_args=NULL;pending_n=0;
    }
    for(size_t i=0;i<16;i++)check_canary(i);
    if(pending_host&&pending_device){
        size_t sum=0;for(size_t i=0;i<pending_bytes;i++)sum+=((const unsigned char *)pending_host)[i];
        const unsigned char expected[8]={0,1,2,3,255,128,85,170};
        int exact=pending_bytes==sizeof(expected)&&memcmp(pending_host,expected,sizeof(expected))==0;
        trace("pending_htod",exact||getenv("MOCK_CUDA_VECTOR")?0:1,sum);
        memcpy(pending_device,pending_host,pending_bytes);
    }
    if(pending_destination&&pending_device){
        trace("pending_dtoh",0,pending_bytes);
        memcpy(pending_destination,pending_device,pending_bytes);
    }
    pending_host=NULL;pending_device=NULL;pending_destination=NULL;pending_bytes=0;
}
static int require_context(void) {return context_live(current)?0:201;}
static void *lookup(CUdeviceptr ptr,size_t count) {
    for(size_t i=0;i<16;i++)if((CUdeviceptr)(uintptr_t)buffers[i].ptr==ptr&&count==buffers[i].size&&buffers[i].owner==current)return buffers[i].ptr;
    return NULL;
}
CUresult cuInit(unsigned flags) {if(flags)return 1;if(fault(0))return 700;trace("init",0,0);return 0;}
CUresult cuDriverGetVersion(int *version) {if(fault(1))return 700;*version=13000;trace("version",0,0);return 0;}
CUresult cuDeviceGet(int *device,int ordinal) {if(fault(2))return 700;if(ordinal!=0)return 101;*device=0;trace("device",0,0);return 0;}
CUresult cuCtxCreate_v2(CUcontext *result,unsigned flags,int device) {
    if(flags||device)return 1;if(fault(3))return 700;
    if(next_context>=16)return 2;
    CUcontext owned=(void *)(uintptr_t)(0x22+next_context);contexts[next_context++]=owned;
    stack[depth++]=current;current=owned;live_context++;*result=owned;trace("create",0,0);return 0;
}
CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if(fault(4))return 700;if(!context_live(ctx))return 201;
    /* Read retained pending source before disposing it: a delayed HtoD host borrow. */
    if(pending_args&&pending_owner!=ctx)abort();complete_pending();
    for(size_t i=0;i<16;i++)if(buffers[i].owner==ctx){free(buffers[i].raw);memset(&buffers[i],0,sizeof(buffers[i]));}
    for(size_t i=0;i<16;i++)if(modules[i].owner==ctx)memset(&modules[i],0,sizeof(modules[i]));
    for(size_t i=0;i<16;i++)if(contexts[i]==ctx)contexts[i]=NULL;
    live_context--;if(current==ctx)current=depth?stack[--depth]:(void *)(uintptr_t)0x11;
    trace("destroy",0,0);return 0;
}
CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    if(fault(5))return 700;if(!context_live(ctx)||depth>=64)return 201;
    stack[depth++]=current;current=ctx;trace("push",0,0);return 0;
}
CUresult cuCtxPopCurrent_v2(CUcontext *result) {
    if(fault(6))return 700;if(!depth)return 201;
    *result=current;current=stack[--depth];
    const char *wrong=getenv("MOCK_CUDA_WRONG_POP");
    if(wrong&&calls[6]==(unsigned)strtoul(wrong,NULL,10))*result=(void *)(uintptr_t)0x99;
    trace("pop",0,0);return 0;
}
CUresult cuCtxSynchronize(void) {
    if(fault(7))return 700;if(require_context())return 201;
    complete_pending();trace("sync",0,0);return 0;
}
CUresult cuMemAlloc_v2(CUdeviceptr *ptr,size_t bytes) {
    if(fault(8))return 700;if(require_context()||!bytes||bytes>16384)return 201;
    for(size_t i=0;i<16;i++)if(!buffers[i].ptr){buffers[i].raw=calloc(1,bytes+16);if(!buffers[i].raw)return 2;memset(buffers[i].raw,0xa5,8);memset((unsigned char*)buffers[i].raw+8+bytes,0xa5,8);buffers[i].ptr=(unsigned char*)buffers[i].raw+8;buffers[i].size=bytes;buffers[i].owner=current;*ptr=(CUdeviceptr)(uintptr_t)buffers[i].ptr;trace("alloc",0,bytes);return 0;}
    return 2;
}
CUresult cuMemFree_v2(CUdeviceptr ptr) {
    if(fault(9))return 700;if(require_context())return 201;
    for(size_t i=0;i<16;i++)if((CUdeviceptr)(uintptr_t)buffers[i].ptr==ptr){if(pending_args){trace("unsafe_pending_free",0,0);abort();}check_canary(i);if(pending_device==buffers[i].ptr){trace("unsafe_pending_free",0,0);pending_device=NULL;pending_host=NULL;pending_destination=NULL;pending_bytes=0;}free(buffers[i].raw);memset(&buffers[i],0,sizeof(buffers[i]));trace("free",0,0);return 0;}
    return 1;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr ptr,const void *host,size_t bytes) {
    if(fault(10))return 700;if(require_context()||!lookup(ptr,bytes))return 201;
    /* Copy is deliberately delayed to explicit synchronization. */
    pending_host=host;pending_device=lookup(ptr,bytes);pending_bytes=bytes;trace("htod",0,bytes);return 0;
}
#ifndef MOCK_MISSING_DTOH
CUresult cuMemcpyDtoH_v2(void *host,CUdeviceptr ptr,size_t bytes) {
    if(fault(11))return 700;if(require_context()||!lookup(ptr,bytes))return 201;
    pending_destination=host;pending_device=lookup(ptr,bytes);pending_bytes=bytes;trace("dtoh",0,bytes);return 0;
}
#endif

/* Load-only ABI compatibility. This synthetic harness intentionally refuses
   the new fixed MoE pack; its numerical proof requires the real GPU driver. */
CUresult cuMemcpyDtoD_v2(CUdeviceptr destination,CUdeviceptr source,size_t bytes) {
    (void)destination;(void)source;(void)bytes;
    return 1;
}
/* Driver::load now resolves cuMemsetD8_v2 eagerly (the `zero` entry point). Same
   load-only policy: this synthetic harness never exercises device zeroing. */
CUresult cuMemsetD8_v2(CUdeviceptr destination,unsigned char value,size_t bytes) {
    (void)destination;(void)value;(void)bytes;
    return 1;
}

/* Driver::load now resolves cuStreamSynchronize eagerly (the stream wait of the chained launches). Same load-only policy as above:
   the synthetic harness never creates a stream. */
CUresult cuStreamSynchronize(void *stream) {
    (void)stream;
    return 1;
}

/* Independent fixed vector ABI fixture. Arithmetic here is a CPU reference;
   it neither interprets nor executes PTX. */
static int exact_image(const char *ptx,int matvec) {
    const char *path=getenv(matvec?"MOCK_CUDA_MATVEC_PTX":"MOCK_CUDA_ADD_PTX");
    if(!path)return 0;
    FILE *source=fopen(path,"rb");if(!source)return 0;
    unsigned char expected[16385];size_t length=fread(expected,1,16384,source);
    if(ferror(source)||!feof(source)||!length){fclose(source);return 0;}
    fclose(source);expected[length]=0;
    if(strlen(ptx)!=length||memcmp(ptx,expected,length+1))return 0;
    return 1;
}
CUresult cuModuleLoadData(void **result,const void *image) {
    if(fault(12))return 700;if(require_context())return 201;
    const char *ptx=image;
    if(!ptx||!strstr(ptx,".version 7.0")||!strstr(ptx,".target sm_75")||!strstr(ptx,".address_size 64"))return 218;
    int matvec=strstr(ptx,".entry leleka_matvec_f32")!=NULL;
    if(!matvec&&!strstr(ptx,".entry leleka_vector_add_f32"))return 218;
    if(!exact_image(ptx,matvec))return 218;
    if(getenv("MOCK_CUDA_NULL_LOAD")){*result=NULL;trace("load_null",0,0);return 0;}
    if(next_module>=16)return 2;
    size_t slot=next_module++;modules[slot].handle=(void *)(uintptr_t)(0x100+slot);
    modules[slot].function=(void *)(uintptr_t)(0x200+slot);modules[slot].owner=current;
    modules[slot].matvec=matvec;
    *result=modules[slot].handle;trace("load",0,0);
    trace(matvec?"module_matvec":"module_add",0,slot);return 0;
}
CUresult cuModuleGetFunction(void **result,void *module,const char *name) {
    if(fault(13))return 700;if(require_context())return 201;
    if(getenv("MOCK_CUDA_NULL_FUNCTION")){*result=NULL;trace("lookup_null",0,0);return 0;}
    for(size_t i=0;i<16;i++)if(modules[i].handle==module&&modules[i].owner==current){
        if(strcmp(name,modules[i].matvec?"leleka_matvec_f32":"leleka_vector_add_f32"))return 201;
        *result=modules[i].function;trace("lookup",0,0);return 0;}
    return 201;
}
CUresult cuModuleUnload(void *module) {
    if(pending_args){trace("unsafe_pending_unload",0,0);abort();}
    if(fault(14))return 700;if(require_context())return 201;
    for(size_t i=0;i<16;i++)if(modules[i].handle==module&&modules[i].owner==current){
        trace(modules[i].matvec?"unload_matvec":"unload_add",0,i);
        memset(&modules[i],0,sizeof(modules[i]));trace("unload",0,0);return 0;
    }
    return 201;
}
static int capture_arguments(void **params,int matvec,uint32_t n,uint32_t columns,uintptr_t stack_address) {
    for(size_t i=0;i<(matvec?5u:4u);i++){
        uintptr_t arg=(uintptr_t)params[i];if(!arg||(arg>stack_address-1048576&&arg<stack_address+1048576))return 0;
        if(i<3){
            uint64_t value=*(uint64_t *)params[i];
            size_t expected=(size_t)n*4;
            if(matvec&&i==0)expected*=columns;
            if(matvec&&i==1)expected=(size_t)columns*4;
            if(!lookup(value,expected))return 0;pending_values[i]=value;
        }
    }
    if(pending_values[2]==pending_values[0]||pending_values[2]==pending_values[1])return 0;
    return 1;
}
static void record_geometry(int matvec,uint32_t n,uint32_t columns,unsigned gx) {
    if(matvec){trace("matvec_rows",0,n);trace("matvec_columns",0,columns);}
    trace("geometry",0,gx);trace("arguments",0,n);
}
CUresult cuLaunchKernel(void *function,unsigned gx,unsigned gy,unsigned gz,
    unsigned bx,unsigned by,unsigned bz,unsigned shared,
    void *stream,void **params,void **extra) {
    if(require_context()||!params||extra||stream||shared||gy!=1||gz!=1||bx!=128||by!=1||bz!=1)return 201;
    int found=0,matvec=0;
    for(size_t i=0;i<16;i++)if(modules[i].function==function&&modules[i].owner==current){
        found=1;matvec=modules[i].matvec;
    }
    if(!found)return 201;
    uintptr_t stack_address=(uintptr_t)&found;
    uintptr_t table_address=(uintptr_t)params;
    if(table_address>stack_address-1048576&&table_address<stack_address+1048576){trace("stack_arguments",1,0);return 1;}
    uint32_t n=*(uint32_t *)params[3];
    if(!n||gx!=(n+127ull)/128)return 1;
    uint32_t columns=matvec?*(uint32_t *)params[4]:0;
    if(matvec&&!columns)return 1;
    if(!capture_arguments(params,matvec,n,columns,stack_address))return 1;
    pending_args=params;pending_n=n;pending_columns=columns;pending_matvec=matvec;pending_owner=current;
    record_geometry(matvec,n,columns,gx);
    if(fault(15))return 700;trace("launch",0,n);return 0;
}
