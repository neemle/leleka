//! Literal generate.cpp expert-cache sizing/retry and STRP profile reader.
//! Counts are planning metadata; only the returned physical cache owns slots.
use super::contract::{Error,Result};
use crate::model_binding::qwen4exp_input::{ModelBinding,MoeMatrixRole};
use leleka_cuda_driver::{Context,OriginalExpertCache};
use std::{fs::File,io::Read,path::Path};

pub(crate) struct OriginalRankedExperts {
    pairs:Vec<(u16,u16)>,requested_slots:u32,
}
impl OriginalRankedExperts {
    /// Original ignores the version and trailing bytes, and preserves order
    /// and duplicate pairs. A different topology is refused before any fill.
    pub(crate) fn read(path:&Path,binding:&ModelBinding)->Result<Self>{
        let mut file=File::open(path).map_err(|_|Error::InputRead)?;
        let mut header=[0u8;24];file.read_exact(&mut header).map_err(|_|Error::InputRead)?;
        if &header[..4]!=b"STRP"{return Err(Error::IdentityMismatch);}
        let word=|at|u32::from_le_bytes(header[at..at+4].try_into().unwrap());
        let (layers,experts,want,count)=(word(8),word(12),word(16),word(20));
        if layers!=binding.layer_count()||experts!=512||count>want{return Err(Error::InvalidDimension);}
        let mut pairs=Vec::new();pairs.try_reserve_exact(count as usize).map_err(|_|Error::InputAllocation)?;
        for _ in 0..count{
            let mut raw=[0u8;4];file.read_exact(&mut raw).map_err(|_|Error::InputRead)?;
            let pair=(u16::from_le_bytes([raw[0],raw[1]]),u16::from_le_bytes([raw[2],raw[3]]));
            if u32::from(pair.0)>=layers||u32::from(pair.1)>=experts{return Err(Error::InvalidDimension);}
            pairs.push(pair);
        }
        Ok(Self{pairs,requested_slots:want})
    }
    pub(crate) fn pairs(&self)->&[(u16,u16)]{&self.pairs}
    pub(crate) fn requested_slots(&self)->u32{self.requested_slots}
    pub(crate) fn is_empty(&self)->bool{self.pairs.is_empty()}
}

#[derive(Clone,Copy)]
pub(crate) struct OriginalCacheOptions {
    /// -1=auto, 0=off, positive=explicit slots, as in Original.
    pub slots:i32,pub reserve_mib:usize,pub prefill_capacity:usize,
    pub prefill_borrow:bool,pub per_layer:bool,
}
struct Geometry{layer_bytes:[usize;48],max_blob:usize}
impl Geometry {
    fn from_binding(binding:&ModelBinding)->Result<Self>{
        if binding.layer_count()!=48{return Err(Error::InvalidDimension);}
        let mut layer_bytes=[0usize;48];
        for (layer,total) in layer_bytes.iter_mut().enumerate(){
            for role in [MoeMatrixRole::Gate,MoeMatrixRole::Up,MoeMatrixRole::Down]{
                let d=binding.moe_preload_descriptor(layer as u32,0,role).map_err(|_|Error::IdentityMismatch)?;
                if d.layer!=layer as u32||d.expert!=Some(0){return Err(Error::IdentityMismatch);}
                *total=total.checked_add(d.bytes).ok_or(Error::Overflow)?;
            }
        }
        let max_blob=*layer_bytes.iter().max().ok_or(Error::InvalidDimension)?;
        if max_blob==0{return Err(Error::InvalidDimension);}
        Ok(Self{layer_bytes,max_blob})
    }
}
struct Plan{slots:usize,sizes:Vec<usize>,blob:usize}
impl Plan {
    fn bytes(&self)->Result<usize>{
        if self.sizes.is_empty(){self.slots.checked_mul(self.blob).ok_or(Error::Overflow)}
        else{self.sizes.iter().try_fold(0usize,|n,&s|n.checked_add(align(s)?).ok_or(Error::Overflow))}
    }
    fn shrink_to(&mut self,keep:usize)->Result<bool>{
        if keep==0{self.slots=0;self.sizes.clear();return Ok(false);}
        if self.sizes.is_empty(){self.slots=keep/self.blob;}
        else{
            let (mut used,mut count)=(0usize,0usize);
            while count<self.sizes.len(){let next=used.checked_add(align(self.sizes[count])?).ok_or(Error::Overflow)?;
                if next>keep{break;}used=next;count+=1;}
            self.sizes.truncate(count);self.slots=count;
        }
        Ok(self.slots>0)
    }
}
fn align(bytes:usize)->Result<usize>{Ok(bytes.checked_add(255).ok_or(Error::Overflow)?&!255)}
fn driver(error:leleka_cuda_driver::Error)->Error{match error{
    leleka_cuda_driver::Error::BudgetExceeded|leleka_cuda_driver::Error::HostAllocation=>Error::InputAllocation,
    leleka_cuda_driver::Error::ContextMismatch=>Error::IdentityMismatch,
    _=>Error::CudaExecution,
}}

/// Real card readings and original sized-prefix / 3/4 retry policy. The caller
/// supplies the actual not-yet-bound MTP head charge, never a guessed reserve.
pub(crate) fn open<'ctx>(binding:&ModelBinding,context:&'ctx Context<'ctx>,options:OriginalCacheOptions,
    profile:Option<&OriginalRankedExperts>,pending_mtp_bind_bytes:usize,
)->Result<Option<OriginalExpertCache<'ctx>>>{
    if options.slots< -1{return Err(Error::InvalidDimension);}
    if options.slots==0{return Ok(None);}
    let geometry=Geometry::from_binding(binding)?;
    let auto=options.slots<0;
    let reserve=options.reserve_mib.checked_mul(1<<20).ok_or(Error::Overflow)?;
    let free=context.memory_info().map_err(driver)?.0;
    let mut slots=if auto{
        let prefill_mib=if options.prefill_capacity>0&&!options.prefill_borrow{
            160usize.checked_add(options.prefill_capacity.checked_mul(680).ok_or(Error::Overflow)?/1024).ok_or(Error::Overflow)?
        }else{0};
        let reserved=reserve.checked_add(prefill_mib.checked_mul(1<<20).ok_or(Error::Overflow)?)
            .and_then(|n|n.checked_add(pending_mtp_bind_bytes)).ok_or(Error::Overflow)?;
        free.saturating_sub(reserved)/geometry.max_blob
    }else{options.slots as usize};
    if auto{if let Some(profile)=profile.filter(|p|!p.is_empty()){slots=slots.min(profile.pairs.len());}}
    let mut plan=Plan{slots,sizes:Vec::new(),blob:geometry.max_blob};
    if let Some(profile)=profile.filter(|p|!p.is_empty()&&!options.per_layer&&slots>0){
        // Original rereads the card before sizing variable slots.
        let free=context.memory_info().map_err(driver)?.0;
        let cap=slots.checked_mul(geometry.max_blob).ok_or(Error::Overflow)?.min(free.saturating_sub(reserve));
        plan.sizes.try_reserve_exact(profile.pairs.len()).map_err(|_|Error::InputAllocation)?;
        let mut used=0usize;
        for &(layer,_) in &profile.pairs{
            let bytes=geometry.layer_bytes[usize::from(layer)];
            let next=used.checked_add(align(bytes)?).ok_or(Error::Overflow)?;
            if next>cap{break;}used=next;plan.sizes.push(bytes);
        }
        plan.slots=plan.sizes.len();
    }
    if plan.slots==0{return Ok(None);}
    let (mut failed,mut zero_reads)=(0usize,0usize);
    // Same optional fault-injection knob; no execution is done by this source port.
    let mut fake_fails=std::env::var("STRATA_TEST_CACHE_FAIL").ok().and_then(|s|s.parse::<i32>().ok()).unwrap_or(0);
    for attempt in 0usize..{
        let opened=if fake_fails>0{fake_fails-=1;Err(leleka_cuda_driver::Error::BudgetExceeded)}
            else if plan.sizes.is_empty(){context.original_expert_cache_uniform(plan.slots,48,512,geometry.max_blob)}
            else{context.original_expert_cache_sized(&plan.sizes,48,512)};
        let mut cache=match opened{
            Ok(cache)=>cache,
            Err(primary)=>{
                if auto&&failed<8&&plan.shrink_to(plan.bytes()?/4*3)?{failed+=1;continue;}
                return Err(driver(primary));
            },
        };
        if !auto||attempt-failed>=6{cache.set_per_layer_admission(options.per_layer);return Ok(Some(cache));}
        let free=cache.zero_written_free_info().map_err(driver)?;
        if free>=reserve.saturating_sub(64<<20){cache.set_per_layer_admission(options.per_layer);return Ok(Some(cache));}
        let mut give=reserve.saturating_sub(free).checked_add(64<<20).ok_or(Error::Overflow)?;
        if free<16<<20{zero_reads+=1;give=give.max(if zero_reads<=2{1<<30}else{cache.bytes()/4});}
        let keep=cache.bytes().saturating_sub(give);
        cache.close().map_err(driver)?;
        if !plan.shrink_to(keep)?{return Ok(None);}
    }
    unreachable!()
}
