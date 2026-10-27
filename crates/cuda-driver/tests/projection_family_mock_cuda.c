/* Test-only common quantizer protocol fixture; original byte-owner fixture unchanged.
   This mock proves routing/lifetime/refusals, NOT GPU arithmetic parity. */
#define cuModuleLoadData old_load
#define cuModuleGetFunction old_get
#define cuModuleUnload old_unload
#define cuLaunchKernel old_launch
#define cuCtxSynchronize old_sync
#define cuCtxDestroy_v2 old_destroy
#define cuCtxPopCurrent_v2 old_pop
#define cuMemFree_v2 old_free
#include "mock_cuda.c"
#undef cuModuleLoadData
#undef cuModuleGetFunction
#undef cuModuleUnload
#undef cuLaunchKernel
#undef cuCtxSynchronize
#undef cuCtxDestroy_v2
#undef cuCtxPopCurrent_v2
#undef cuMemFree_v2
#include <math.h>
static void **qargs;
static uint64_t qp[3];
static uint32_t qrows,qcols;
static int qkind;
static int qformat;
static int restore_fault;
static int qfail(const char*name){const char*v=getenv("MOCK_CUDA_FAMILY_FAIL");if(!v)return 0;char buf[128];snprintf(buf,sizeof buf,"%s",v);for(char*t=strtok(buf,",");t;t=strtok(NULL,","))if(!strcmp(t,name))return 1;return 0;}
static int exact_q6_pair_image(const char *image,int format){
 const char*path=getenv(format==0?"MOCK_CUDA_FAMILY_PTX":format==8?"MOCK_CUDA_FAMILY_Q8_PTX":format==10?"MOCK_CUDA_FAMILY_Q4K_PTX":format==11?"MOCK_CUDA_FAMILY_IQ3S_PTX":format==18?"MOCK_CUDA_FAMILY_IQ3XXS_PTX":format==19?"MOCK_CUDA_FAMILY_IQ2S_PTX":format==20?"MOCK_CUDA_FAMILY_IQ4NL_PTX":format==21?"MOCK_CUDA_FAMILY_IQ4XS_PTX":format==42?"MOCK_CUDA_FAMILY_Q2_PTX":format==6?"MOCK_CUDA_Q6_PTX":"MOCK_CUDA_Q5_PTX");if(!path)return 0;FILE*f=fopen(path,"rb");if(!f)return 0;fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);if(n<=0||n>262144){fclose(f);return 0;}char*p=malloc((size_t)n+1);if(!p)abort();if(fread(p,1,n,f)!=(size_t)n)abort();p[n]=0;int ok=strcmp(p,image)==0;free(p);fclose(f);return ok;
}
static const char*family_complete_label(int f){return f==42?"family_q2_projection_complete":f==18?"family_iq3xxs_projection_complete":f==11?"family_iq3s_projection_complete":f==19?"family_iq2s_projection_complete":f==20?"family_iq4nl_projection_complete":f==21?"family_iq4xs_projection_complete":f==10?"family_q4k_projection_complete":f==8?"family_projection_complete":f==6?"q6_projection_complete":"q5_projection_complete";}
static const char*family_module_label(int f){return f==42?"module_family_q2":f==18?"module_family_iq3xxs":f==11?"module_family_iq3s":f==19?"module_family_iq2s":f==20?"module_family_iq4nl":f==21?"module_family_iq4xs":f==10?"module_family_q4k":f==8?"module_family_q8":f==0?"module_family_quantizer":f==6?"module_q6":"module_q5";}
static const char*family_launch_label(int f,int k){return f==42?"family_q2_projection_launch":f==18?"family_iq3xxs_projection_launch":f==11?"family_iq3s_projection_launch":f==19?"family_iq2s_projection_launch":f==20?"family_iq4nl_projection_launch":f==21?"family_iq4xs_projection_launch":f==10?"family_q4k_projection_launch":f==8?"family_projection_launch":f==0?"family_quant_launch":f==6?(k==1?"q6_quant_launch":"q6_projection_launch"):(k==1?"q5_quant_launch":"q5_projection_launch");}
static void qcomplete(void){
 if(!qargs)return;
 for(size_t i=0;i<3;i++)if(*(uint64_t*)qargs[i]!=qp[i])abort();
 if(*(uint32_t*)qargs[3]!=(qkind==1?qcols:qrows))abort();
 if(qkind==2&&*(uint32_t*)qargs[4]!=qcols)abort();
 if(qkind==1){
  float*x=(float*)(uintptr_t)qp[0];unsigned char*q=(unsigned char*)(uintptr_t)qp[1];uint32_t*s=(uint32_t*)(uintptr_t)qp[2];
  for(uint32_t b=0;b<qcols/32;b++){float a=0,sum=0;int bad=0;for(unsigned i=0;i<32;i++){float v=x[b*32+i];if(!isfinite(v)){bad=1;continue;}a=fmaxf(a,fabsf(v));sum+=v;}float d=a/127.0f;
   if(bad)*s|=1;else if((a!=0&&d==0)||!isfinite(d)||fabsf(d)>=65520||!isfinite(sum)||fabsf(sum)>=65520)*s|=2;
   /* Delayed write proves arguments/scratch survive completion. Math is NOT
      the native half/reduction oracle; successful mock scratch is synthetic. */
   memset(q+b*36,0,36);
  } if(qformat==0&&getenv("MOCK_FAMILY_STATUS"))*s=(uint32_t)strtoul(getenv("MOCK_FAMILY_STATUS"),NULL,0); trace(qformat==0?"family_quant_complete":qformat==6?"q6_quant_complete":"q5_quant_complete",0,qcols);
 }else{float*y=(float*)(uintptr_t)qp[2];for(uint32_t r=0;r<qrows;r++)y[r]=17.0f+(float)r;trace(family_complete_label(qformat),0,qrows);}
 qargs=NULL;for(size_t i=0;i<16;i++)check_canary(i);
}
CUresult cuCtxSynchronize(void){if(fault(7))return 700;if(require_context())return 201;int attempted=qargs!=NULL;
 if(attempted&&qfail(qkind==1?"quant_sync":"projection_sync")){restore_fault=qfail(qkind==1?"quant_restore":"projection_restore");trace("sync",700,0);return 700;}
 qcomplete();if(attempted&&qfail(qkind==1?"quant_restore":"projection_restore"))restore_fault=1;
 complete_pending();trace("sync",0,0);return 0;}
CUresult cuCtxPopCurrent_v2(CUcontext*out){if(restore_fault){restore_fault=0;trace("pop",700,0);return 700;}return old_pop(out);}
CUresult cuMemFree_v2(CUdeviceptr ptr){if(qargs&&(ptr==qp[0]||ptr==qp[1]||ptr==qp[2])){trace("unsafe_q6_pending_free",1,0);abort();}return old_free(ptr);}
CUresult cuCtxDestroy_v2(CUcontext c){qcomplete();return old_destroy(c);}
CUresult cuModuleLoadData(void **out,const void*image){
 const char*p=image;if(!p||(!strstr(p,"leleka_quantize_q8_1")&&!strstr(p,"leleka_q8_0_q8_1_dense")&&!strstr(p,"leleka_q4_k_q8_1_dense")&&!strstr(p,"leleka_iq3_s_q8_1_routed")&&!strstr(p,"leleka_iq3_xxs_q8_1_routed")&&!strstr(p,"leleka_iq2_s_q8_1_routed")&&!strstr(p,"leleka_iq4_nl_q8_1_dense")&&!strstr(p,"leleka_iq4_nl_q8_1_routed")&&!strstr(p,"leleka_iq4_xs_q8_1_dense")&&!strstr(p,"leleka_iq4_xs_q8_1_routed")&&!strstr(p,"leleka_q2_0_q8_1_routed")))return old_load(out,image);
 if(fault(12))return 700;if(require_context())return 201;int format=strstr(p,"leleka_q2_0_q8_1_routed")?42:strstr(p,"leleka_iq3_xxs_q8_1_routed")?18:strstr(p,"leleka_iq4_xs_q8_1_dense")||strstr(p,"leleka_iq4_xs_q8_1_routed")?21:strstr(p,"leleka_iq4_nl_q8_1_dense")||strstr(p,"leleka_iq4_nl_q8_1_routed")?20:strstr(p,"leleka_iq2_s_q8_1_routed")?19:strstr(p,"leleka_q4_k_q8_1_dense")?10:strstr(p,"leleka_iq3_s_q8_1_routed")?11:strstr(p,"leleka_q8_0_q8_1_dense")?8:strstr(p,"leleka_q6_k_q8_1")?6:strstr(p,"leleka_q5_k_q8_1")?5:0;if(!exact_q6_pair_image(p,format))return 218;
 if(getenv("MOCK_CUDA_NULL_LOAD")){*out=NULL;trace("load_null",0,0);return 0;}
 if(next_module>=16)return 2;size_t i=next_module++;modules[i].handle=(void*)(uintptr_t)(0x100+i);modules[i].function=(void*)(uintptr_t)(0x200+i);modules[i].owner=current;modules[i].matvec=format==42?12:format==18?6:format==10?7:format==11?8:format==19?9:format==20?10:format==21?11:format==8?5:format==0?4:format==6?2:3;*out=modules[i].handle;trace("load",0,0);trace(family_module_label(format),0,i);return 0;
}
CUresult cuModuleGetFunction(void**out,void*mod,const char*name){
 for(size_t i=0;i<16;i++)if(modules[i].handle==mod&&(modules[i].matvec>=2&&modules[i].matvec<=12)){
  if(fault(13))return 700;if(require_context()||modules[i].owner!=current)return 201;
  if(getenv("MOCK_CUDA_NULL_FUNCTION")){*out=NULL;trace("lookup_null",0,0);return 0;}
  int quant=(modules[i].matvec==2||modules[i].matvec==3||modules[i].matvec==4)&&!strcmp(name,"leleka_quantize_q8_1"),proj=modules[i].matvec!=4&&!strcmp(name,modules[i].matvec==6?"leleka_iq3_xxs_q8_1_routed":modules[i].matvec==7?"leleka_q4_k_q8_1_dense":modules[i].matvec==8?"leleka_iq3_s_q8_1_routed":modules[i].matvec==9?"leleka_iq2_s_q8_1_routed":modules[i].matvec==10?(strstr(name,"_dense")?"leleka_iq4_nl_q8_1_dense":"leleka_iq4_nl_q8_1_routed"):modules[i].matvec==11?(strstr(name,"_dense")?"leleka_iq4_xs_q8_1_dense":"leleka_iq4_xs_q8_1_routed"):modules[i].matvec==12?"leleka_q2_0_q8_1_routed":modules[i].matvec==5?"leleka_q8_0_q8_1_dense":modules[i].matvec==2?"leleka_q6_k_q8_1":"leleka_q5_k_q8_1");if(!quant&&!proj)return 201;
  *out=(void*)(uintptr_t)((quant?0x200:0x300)+i);trace("lookup",0,0);trace(quant?"lookup_quant":"lookup_projection",0,0);return 0;
 }return old_get(out,mod,name);
}
CUresult cuModuleUnload(void*mod){if(qargs){trace("unsafe_pending_unload",1,0);abort();}return old_unload(mod);}
static int heap_arg(void*p,uintptr_t stackaddr){uintptr_t a=(uintptr_t)p;return a&&(a<stackaddr-1048576||a>stackaddr+1048576);}
CUresult cuLaunchKernel(void*f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned shared,void*stream,void**args,void**extra){
 int kind=0;for(size_t i=0;i<16;i++)if((modules[i].matvec>=2&&modules[i].matvec<=12)&&modules[i].owner==current){int fmt=modules[i].matvec==12?42:modules[i].matvec==6?18:modules[i].matvec==7?10:modules[i].matvec==8?11:modules[i].matvec==9?19:modules[i].matvec==10?20:modules[i].matvec==11?21:modules[i].matvec==5?8:modules[i].matvec==4?0:modules[i].matvec==2?6:5;if(f==(void*)(uintptr_t)(0x200+i)){kind=1;qformat=fmt;}if(f==(void*)(uintptr_t)(0x300+i)){kind=2;qformat=fmt;}}
 if(!kind)return old_launch(f,gx,gy,gz,bx,by,bz,shared,stream,args,extra);
 if(require_context()||!args||extra||stream||shared||gy!=1||gz!=1||bz!=1)return 201;uintptr_t sp=(uintptr_t)&kind;
 if(!heap_arg(args,sp))abort();for(size_t i=0;i<(kind==1?4u:5u);i++)if(!heap_arg(args[i],sp))abort();
 uint32_t rows=kind==1?0:*(uint32_t*)args[3],cols=*(uint32_t*)args[kind==1?3:4];if(!cols||cols%((qformat==0||qformat==8||qformat==20)?32:qformat==42?64:256))return 1;
 if(kind==1){if(bx!=256||by!=1||gx!=(cols+255ull)/256)return 1;}
 else{if(!rows||bx!=32||by!=4||gx!=((qformat==18||qformat==11||qformat==19||qformat==20||qformat==21||qformat==42||cols<((qformat==6||qformat==8)?1024:qformat==21?4096:2048))?(rows+3ull)/4:rows))return 1;}
 for(size_t i=0;i<3;i++)qp[i]=*(uint64_t*)args[i];
 size_t qbytes=(size_t)cols/32*36;
 if(kind==1){if(!lookup(qp[0],(size_t)cols*4)||!lookup(qp[1],qbytes)||!lookup(qp[2],4))return 1;}
 else{if(!lookup(qp[0],(size_t)rows*(cols/((qformat==8||qformat==20)?32:qformat==42?64:256))*(qformat==18?98:qformat==10?144:qformat==11?110:qformat==19?82:qformat==20?18:qformat==21?136:qformat==42?18:qformat==8?34:qformat==6?210:176))||!lookup(qp[1],qbytes)||!lookup(qp[2],(size_t)rows*4))return 1;}
 if(qp[0]==qp[1]||qp[0]==qp[2]||qp[1]==qp[2])return 1;
 qkind=kind;qargs=args;qrows=rows;qcols=cols;trace(family_launch_label(qformat,kind),0,gx);trace("family_columns",0,cols);trace("family_rows",0,rows);
 if(fault(15)||qfail(kind==1?"quant_launch":"projection_launch")){trace("launch",700,kind);return 700;}trace("launch",0,kind);return 0;
}
