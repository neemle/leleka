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
static const CUcontext owned=(void *)(uintptr_t)0x22;
static int live_context;
static unsigned failed_mask;
static struct {void *ptr;size_t size;} buffers[16];
static const void *pending_host;
static void *pending_device;
static size_t pending_bytes;
static void *pending_destination;
static unsigned calls[16];
static const char *names[]={"init","version","device","create","destroy","push","pop","sync","alloc","free","htod","dtoh"};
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
static void complete_pending(void) {
    if(pending_host&&pending_device){
        size_t sum=0;for(size_t i=0;i<pending_bytes;i++)sum+=((const unsigned char *)pending_host)[i];
        const unsigned char expected[8]={0,1,2,3,255,128,85,170};
        int exact=pending_bytes==sizeof(expected)&&memcmp(pending_host,expected,sizeof(expected))==0;
        trace("pending_htod",exact?0:1,sum);memcpy(pending_device,pending_host,pending_bytes);
    }
    if(pending_destination&&pending_device){trace("pending_dtoh",0,pending_bytes);memcpy(pending_destination,pending_device,pending_bytes);}
    pending_host=NULL;pending_device=NULL;pending_destination=NULL;pending_bytes=0;
}
static int require_context(void) {return current==owned&&live_context?0:201;}
static void *lookup(CUdeviceptr ptr,size_t count) {
    for(size_t i=0;i<16;i++)if((CUdeviceptr)(uintptr_t)buffers[i].ptr==ptr&&count==buffers[i].size)return buffers[i].ptr;
    return NULL;
}
CUresult cuInit(unsigned flags) {if(flags)return 1;if(fault(0))return 700;trace("init",0,0);return 0;}
CUresult cuDriverGetVersion(int *version) {if(fault(1))return 700;*version=13000;trace("version",0,0);return 0;}
CUresult cuDeviceGet(int *device,int ordinal) {if(fault(2))return 700;if(ordinal!=0)return 101;*device=0;trace("device",0,0);return 0;}
CUresult cuCtxCreate_v2(CUcontext *result,unsigned flags,int device) {
    if(flags||device)return 1;if(fault(3))return 700;
    stack[depth++]=current;current=owned;live_context=1;*result=owned;trace("create",0,0);return 0;
}
CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if(fault(4))return 700;if(ctx!=owned||!live_context)return 201;
    /* Read retained pending source before disposing it: a delayed HtoD host borrow. */
    complete_pending();
    for(size_t i=0;i<16;i++){free(buffers[i].ptr);buffers[i].ptr=NULL;buffers[i].size=0;}
    live_context=0;if(current==owned)current=(void *)(uintptr_t)0x11;
    trace("destroy",0,0);return 0;
}
CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    if(fault(5))return 700;if(ctx!=owned||!live_context||depth>=64)return 201;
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
    if(fault(8))return 700;if(require_context()||!bytes||bytes>1024)return 201;
    for(size_t i=0;i<16;i++)if(!buffers[i].ptr){buffers[i].ptr=calloc(1,bytes);buffers[i].size=bytes;*ptr=(CUdeviceptr)(uintptr_t)buffers[i].ptr;trace("alloc",0,bytes);return 0;}
    return 2;
}
CUresult cuMemFree_v2(CUdeviceptr ptr) {
    if(fault(9))return 700;if(require_context())return 201;
    for(size_t i=0;i<16;i++)if((CUdeviceptr)(uintptr_t)buffers[i].ptr==ptr){if(pending_device==buffers[i].ptr){trace("unsafe_pending_free",0,0);pending_device=NULL;pending_host=NULL;pending_destination=NULL;pending_bytes=0;}free(buffers[i].ptr);buffers[i].ptr=NULL;buffers[i].size=0;trace("free",0,0);return 0;}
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
