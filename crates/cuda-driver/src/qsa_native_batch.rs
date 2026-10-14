//! Closed Original prompt K/V/Q and index projections; no decode substitution.
//! Registration/export and sealed assets are owned by Root integration.
use super::*;
use crate::ple_batch_ffi::{BatchArg as A, KernelArguments, KernelModule};
use crate::NativeBatchWorkspace;

const PTX: &[u8] = include_bytes!("qsa_native_batch.ptx");
// Root binds the exact pinned group32 native dequant asset after source integration.
const DEQUANT_PTX: Option<&[u8]> = Some(concat!(include_str!("offline_native_dequant_f16.ptx"), "\0").as_bytes());
const RESERVE: usize = 128 * 1024 * 1024;
const SIZES: [usize; 8] = [67108864, 64*6144*4, 64*6144*4,
    64*6144*2, 64*2560*2, 64*2560*2, 64*12288*4, 12];
pub const QSA_NATIVE_BATCH_BYTES: usize = 67108864 + 64*(6144*4*2+6144*2+2560*2*2+12288*4)+12;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaNativeKind { Q4K, Q5K, Q6K, Iq4Xs }
impl QsaNativeKind {
    fn entry(self)->usize {match self {Self::Q4K=>0,Self::Q5K=>1,Self::Q6K=>2,Self::Iq4Xs=>3}}
    fn block(self)->usize { match self { Self::Q4K=>144,Self::Q5K=>176,Self::Q6K=>210,Self::Iq4Xs=>136 } }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaNativePacking { HighOnly, HighAndLow }
pub struct QsaNativeProjections {
    pub k: Box<[f32]>, pub v: Box<[f32]>, pub q: Box<[f32]>,
    pub index_k: Box<[f32]>, pub index_q: Box<[f32]>,
}
pub struct QsaNativeBatchWorkspace<'ctx> {
    capacity: usize, sizes: [usize;8],
    context: &'ctx Context<'ctx>, buffers: [Option<DeviceBuffer<'ctx>>;8],
    packing: QsaNativePacking, module: Option<KernelModule>, dequant: Option<KernelModule>,
    scalars: Box<[f32;3]>, failed: bool,
}
impl Context<'_> {
    pub fn qsa_native_batch_workspace(&self, packing:QsaNativePacking)->Result<QsaNativeBatchWorkspace<'_>> {
        QsaNativeBatchWorkspace::new(self,packing)
    }
    pub fn qsa_native_batch_workspace_for_prompt(&self, packing:QsaNativePacking, capacity:usize)->Result<QsaNativeBatchWorkspace<'_>> {
        QsaNativeBatchWorkspace::new_capacity(self,packing,capacity)
    }
}
fn encoded(values:&[f32])->Result<Vec<u8>> {
    let mut bytes=Vec::new();
    bytes.try_reserve_exact(values.len().checked_mul(4).ok_or(Error::HostAllocation)?)
        .map_err(|_|Error::HostAllocation)?;
    bytes.extend(values.iter().flat_map(|v|v.to_le_bytes())); Ok(bytes)
}
impl<'ctx> QsaNativeBatchWorkspace<'ctx> {
    fn new(context:&'ctx Context<'ctx>,packing:QsaNativePacking)->Result<Self> {
        Self::new_capacity(context,packing,64)
    }
    fn new_capacity(context:&'ctx Context<'ctx>,packing:QsaNativePacking,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        let mut sizes=SIZES; for size in &mut sizes[1..7] {*size=(*size/64).checked_mul(capacity).ok_or(Error::BudgetExceeded)?;}
        // Source-only asset refuses before allocations; no fake dequant producer.
        let dequant_ptx=DEQUANT_PTX.ok_or(Error::InvalidDriverValue("QSA native dequant unsealed"))?;
        if PTX.starts_with(b"// UNSEALED") { return Err(Error::InvalidDriverValue("QSA native asset unsealed")); }
        if context.is_poisoned() { return Err(Error::ContextPoisoned); }
        let required=sizes.iter().try_fold(0usize,|sum,n|sum.checked_add(*n).ok_or(Error::BudgetExceeded))?.checked_add(RESERVE).ok_or(Error::BudgetExceeded)?;
        if context.allocated_bytes().checked_add(required).is_none_or(|n|n>context.budget_bytes())
            || context.memory_info()?.0<required { return Err(Error::BudgetExceeded); }
        let mut owner=Self {capacity,sizes,context,buffers:std::array::from_fn(|_|None),packing,module:None,dequant:None,
            scalars:Box::new([1.,0.,1.]),failed:false};
        let operation=(|| {
            for (i,n) in sizes.into_iter().enumerate() { owner.buffers[i]=Some(context.allocate(n)?); }
            let guard=context.enter()?;
            let loaded=(|| {
                owner.module=Some(KernelModule::load(PTX,&[c"qsa_pack",c"qsa_gate_pack",c"qsa_scan_half"])?);
                owner.dequant=Some(KernelModule::load(dequant_ptx,&[c"leleka_native_dequant_f16_q4_k",c"leleka_native_dequant_f16_q5_k",c"leleka_native_dequant_f16_q6_k",c"leleka_native_dequant_f16_iq4_xs"])?);
                Ok(())
            })();
            let pop=guard.finish();
            if pop.is_err() {context.poison();context.retain_driver();}
            combine(loaded,pop)?;
            if context.memory_info()?.0<RESERVE {return Err(Error::BudgetExceeded);}
            Ok(())
        })();
        if let Err(primary)=operation {let _=owner.close();return Err(primary);} Ok(owner)
    }
    pub fn prompt_device_bytes(capacity:usize)->Result<usize> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidQwenShape);}
        Ok(67108864+capacity*(6144*4*2+6144*2+2560*2*2+12288*4)+12)
    }
    pub fn capacity(&self)->usize {self.capacity}
    pub fn allocated_bytes(&self)->usize {self.buffers.iter().flatten().map(DeviceBuffer::len).sum()}
    pub fn is_failed(&self)->bool {self.failed||self.context.is_poisoned()}
    fn handle(&self,slot:usize,bytes:usize)->Result<ffi::BufferHandle> {
        if self.is_failed() {return Err(Error::ContextPoisoned);}
        let b=self.buffers.get(slot).and_then(Option::as_ref).ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(b.context,self.context)||b.len()!=self.sizes[slot]||bytes==0||bytes>b.len() {
            return Err(Error::InvalidQwenShape);
        }
        b.handle.ok_or(Error::ContextPoisoned)?.checked_subspan(b.len(),0,bytes)
    }
    fn admit(&self,t:usize,weights:&[&DeviceBuffer<'_>],ws:&NativeBatchWorkspace<'_>)->Result<()> {
        if !(1..=self.capacity).contains(&t) {return Err(Error::InvalidQwenShape);}
        ws.validate_context(self.context)?;
        for (i,b) in self.buffers.iter().enumerate() {
            let b=b.as_ref().ok_or(Error::ContextPoisoned)?; let h=self.handle(i,b.len())?;
            ws.reject_alias(h,b.len())?;
            for other in self.buffers[..i].iter().flatten() {
                if h.overlaps(b.len(),other.handle.ok_or(Error::ContextPoisoned)?,other.len()) {return Err(Error::OutputAliasesInput);}
            }
            for w in weights {
                if !std::ptr::eq(w.context,self.context) {return Err(Error::ContextMismatch);}
                let wh=w.handle.ok_or(Error::ContextPoisoned)?;
                if h.overlaps(b.len(),wh,w.len()) {return Err(Error::OutputAliasesInput);}
                ws.reject_alias(wh,w.len())?;
            }
        } Ok(())
    }
    fn weight(&self,w:&DeviceBuffer<'_>,n:usize,k:usize,kind:Option<QsaNativeKind>)->Result<ffi::BufferHandle> {
        let bytes=match kind {Some(kind)=>n*(k/256)*kind.block(),None=>n*k*2};
        if !std::ptr::eq(w.context,self.context) {return Err(Error::ContextMismatch);}
        if w.len()!=bytes {return Err(Error::InvalidQwenShape);}
        let h=w.handle.ok_or(Error::ContextPoisoned)?; h.validate_projection_extent(bytes,2)?; Ok(h)
    }
    fn upload(&mut self,slot:usize,values:&[f32])->Result<()> {
        if values.iter().any(|v|!v.is_finite()) {return Err(Error::InvalidDriverValue("QSA native finite input"));}
        let result=self.buffers[slot].as_mut().ok_or(Error::ContextPoisoned)?.copy_from_range(0,&encoded(values)?);
        if result.is_err() {self.failed=true;} result
    }
    fn download(&mut self,t:usize,n:usize)->Result<Box<[f32]>> {
        let size=t*n*4;let handle=self.handle(6,size)?;
        let mut bytes=Vec::new();bytes.try_reserve_exact(size).map_err(|_|Error::HostAllocation)?;
        bytes.resize(size,0);
        let guard=self.context.enter()?;
        let copy=self.context.driver.api.copy_to(handle,&mut bytes);
        let sync=self.context.driver.api.synchronize();let pop=guard.finish();
        if copy.is_err()||sync.is_err()||pop.is_err() {self.failed=true;}
        if sync.is_err()||pop.is_err() {
            self.context.poison();self.context.retain_driver();std::mem::forget(bytes);
            return combine(combine(copy,sync),pop).map(|()| unreachable!("uncertain readback remains primary"));
        }
        combine(combine(copy,sync),pop)?;
        let mut values=Vec::new(); values.try_reserve_exact(t*n).map_err(|_|Error::HostAllocation)?;
        values.extend(bytes.as_chunks::<4>().0.iter().map(|v|f32::from_le_bytes(*v)));
        if values.iter().any(|v|!v.is_finite()) {return Err(Error::NonFiniteMmqOutput("QSA native projection"));}
        Ok(values.into_boxed_slice())
    }
    #[allow(clippy::too_many_arguments)] // Closed role shapes, not arbitrary GEMM.
    fn project(&mut self,t:usize,n:usize,k:usize,weight:ffi::BufferHandle,kind:Option<QsaNativeKind>,
        out_gate:bool,ws:&mut NativeBatchWorkspace<'ctx>)->Result<Box<[f32]>> {
        let blas=ws.blas()?; let context=self.context;
        let x=self.handle(1,t*k*4)?; let packed=self.handle(3,t*k*2)?;
        let high=self.handle(4,t*2560*2)?; let low=self.handle(5,t*2560*2)?;
        let y=self.handle(6,t*n*4)?; let scratch=self.handle(0,n*k*2)?;
        let status=self.handle(7,12)?;
        let mut pack=KernelArguments::new(vec![A::Address(x),A::Address(packed),A::Address(high),A::Address(low),A::I64((t*k)as i64)]);
        let mut gate=KernelArguments::new(vec![A::Address(x),A::Address(self.handle(2,t*6144*4)?),A::Address(packed),A::I64((t*6144)as i64)]);
        let mut input_scan=KernelArguments::new(vec![A::Address(if kind.is_some(){packed}else{high}),A::Address(status),A::I64((t*k)as i64),A::U32(0),A::U32(if kind.is_some(){0x7c00}else{0x7f80})]);
        let mut low_scan=KernelArguments::new(vec![A::Address(low),A::Address(status),A::I64((t*k)as i64),A::U32(0),A::U32(0x7f80)]);
        // Exact pinned generic group32 decoder contract; Root binds the asset.
        let mut dequant=KernelArguments::new(vec![A::Address(weight),A::I64((k/256*kind.map_or(0,QsaNativeKind::block))as i64),A::I64(0),A::I64(n as i64),A::I64((k/32)as i64),A::Address(scratch)]);
        let mut weight_scan=KernelArguments::new(vec![A::Address(scratch),A::Address(status),A::I64((n*k)as i64),A::U32(1),A::U32(0x7c00)]);
        let zero=vec![0u8;12]; let mut flags=vec![0u8;12];
        let guard=context.enter()?;
        let operation=(|| {
            context.driver.api.copy_from(status,&zero)?;
            // Pageable legacy H2D/reset must complete before nonblocking vendor stream.
            context.driver.api.synchronize()?;
            let module=self.module.as_ref().ok_or(Error::ContextPoisoned)?;
            module.launch(if out_gate{1}else{0},(t*k).div_ceil(256)as u32,256,blas.stream(),if out_gate{&mut gate}else{&mut pack})?;
            module.launch(2,(t*k).div_ceil(256)as u32,256,blas.stream(),&mut input_scan)?;
            if kind.is_none()&&self.packing==QsaNativePacking::HighAndLow {
                module.launch(2,(t*k).div_ceil(256)as u32,256,blas.stream(),&mut low_scan)?;
            }
            let [alpha,beta0,beta1]=self.scalars.as_ref();
            if kind.is_some() {
                self.dequant.as_ref().ok_or(Error::ContextPoisoned)?.launch(kind.ok_or(Error::UnsupportedProjection)?.entry(),(n*k/32).div_ceil(256)as u32,256,blas.stream(),&mut dequant)?;
                module.launch(2,(n*k).div_ceil(256)as u32,256,blas.stream(),&mut weight_scan)?;
                blas.gemm_f16(packed,scratch,y,t as i32,n as i32,k as i32,alpha,beta0)?;
            } else {
                blas.gemm_bf16(high,weight,y,t as i32,n as i32,k as i32,alpha,beta0)?;
                if self.packing==QsaNativePacking::HighAndLow {blas.gemm_bf16(low,weight,y,t as i32,n as i32,k as i32,alpha,beta1)?;}
            } Ok(())
        })();
        let sync=blas.synchronize();
        let read=if sync.is_ok(){context.driver.api.copy_to(status,&mut flags)}else{Ok(())};
        let pop=guard.finish();
        if operation.is_err()||sync.is_err()||read.is_err()||pop.is_err() {
            self.failed=true; ws.mark_failed(); context.poison();context.retain_driver();
        }
        if sync.is_err()||read.is_err()||pop.is_err() {
            std::mem::forget((pack,gate,input_scan,low_scan,dequant,weight_scan,zero,flags));
            return combine(combine(combine(operation,sync),read),pop).map(|()| unreachable!("failed drain remains primary"));
        }
        if operation.is_err() {
            // A failed legacy upload may retain pageable staging even when the
            // independent vendor stream drained. Preserve primary and operands.
            std::mem::forget((pack,gate,input_scan,low_scan,dequant,weight_scan,zero,flags));
            return combine(combine(combine(operation,sync),read),pop).map(|()| unreachable!("failed command remains primary"));
        }
        combine(combine(combine(operation,sync),read),pop)?;
        if flags[8..].iter().any(|v|*v!=0) {self.failed=true;return Err(Error::InvalidDriverValue("QSA native unused finite status"));}
        if flags.as_chunks::<4>().0.iter().any(|v|u32::from_le_bytes(*v)>1) {
            self.failed=true; return Err(Error::InvalidDriverValue("QSA native unknown finite status"));
        }
        if flags[..8].iter().any(|v|*v!=0) {return Err(Error::NonFiniteMmqOutput("QSA native packed input/weight"));}
        self.download(t,n)
    }
    pub fn project_inputs(&mut self,t:usize,mixed:&[f32],weights:[&DeviceBuffer<'_>;5],
        kinds:[QsaNativeKind;3],ws:&mut NativeBatchWorkspace<'ctx>)->Result<QsaNativeProjections> {
        self.admit(t,&weights,ws)?;
        if mixed.len()!=t*2560 {return Err(Error::InvalidQwenShape);}
        if !matches!(kinds[0],QsaNativeKind::Q6K|QsaNativeKind::Iq4Xs)
            || !matches!(kinds[1],QsaNativeKind::Q5K|QsaNativeKind::Q6K) {return Err(Error::UnsupportedProjection);}
        let widths=[512,512,12288,128,512]; let mut handles=[self.handle(0,2)?;5];
        for i in 0..5 {handles[i]=self.weight(weights[i],widths[i],2560,if i<3{Some(kinds[i])}else{None})?;}
        self.upload(1,mixed)?;
        let k=self.project(t,512,2560,handles[0],Some(kinds[0]),false,ws)?;
        let v=self.project(t,512,2560,handles[1],Some(kinds[1]),false,ws)?;
        let q=self.project(t,12288,2560,handles[2],Some(kinds[2]),false,ws)?;
        let index_k=self.project(t,128,2560,handles[3],None,false,ws)?;
        let index_q=self.project(t,512,2560,handles[4],None,false,ws)?;
        Ok(QsaNativeProjections{k,v,q,index_k,index_q})
    }
    pub fn project_out(&mut self,t:usize,attended:&[f32],gates:&[f32],weight:&DeviceBuffer<'_>,
        kind:QsaNativeKind,ws:&mut NativeBatchWorkspace<'ctx>)->Result<Box<[f32]>> {
        self.admit(t,&[weight],ws)?;
        if attended.len()!=t*6144||gates.len()!=t*6144 {return Err(Error::InvalidQwenShape);}
        if !matches!(kind,QsaNativeKind::Q4K|QsaNativeKind::Q6K) {return Err(Error::UnsupportedProjection);}
        let w=self.weight(weight,2560,6144,Some(kind))?;
        self.upload(1,attended)?;self.upload(2,gates)?;
        self.project(t,2560,6144,w,Some(kind),true,ws)
    }
    pub fn close(mut self)->Result<()> {self.close_inner()}
    fn close_inner(&mut self)->Result<()> {
        let mut result=Ok(());
        for slot in &mut self.buffers {if let Some(b)=slot.take(){result=combine(result,b.release());}}
        let guard=self.context.enter();
        if let Ok(guard)=guard {
            if !self.context.is_poisoned() {
                if let Some(m)=self.module.take(){result=combine(result,m.close());}
                if let Some(m)=self.dequant.take(){result=combine(result,m.close());}
            } else {if let Some(m)=self.module.take(){std::mem::forget(m);}if let Some(m)=self.dequant.take(){std::mem::forget(m);}}
            result=combine(result,guard.finish());
        } else {
            if let Some(m)=self.module.take(){std::mem::forget(m);}
            if let Some(m)=self.dequant.take(){std::mem::forget(m);}
            result=combine(result,Err(Error::ContextPoisoned));
        }
        result
    }
}
impl Drop for QsaNativeBatchWorkspace<'_> {
    fn drop(&mut self) {let _=self.close_inner();}
}
