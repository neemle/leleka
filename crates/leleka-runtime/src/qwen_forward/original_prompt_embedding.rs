//! Genuine native token table owner loaded before the expert cache budget is
//! planned. It is tied to one admitted model and the actual CUDA context.
use super::*;
use leleka_cuda_driver::{Context,DeviceBuffer,OriginalMtpEmbedding};
pub(in crate::qwen_forward) struct OriginalPromptEmbedding<'ctx>{
    binding:BindingIdentity,context:&'ctx Context<'ctx>,table:Option<std::rc::Rc<DeviceBuffer<'ctx>>>,
    kind:i32,row_bytes:usize,vocabulary:usize,failed:bool,
}
impl<'ctx> OriginalPromptEmbedding<'ctx>{
    pub(in crate::qwen_forward) fn load(binding:&ModelBinding,context:&'ctx Context<'ctx>)->Result<Self>{
        let(kind,row_bytes,vocabulary,bytes)=binding.native_embedding_layout().map_err(|_|Error::InputRead)?;
        let kind=i32::try_from(kind).map_err(|_|Error::InvalidDimension)?;
        let mut table=context.allocate(bytes).map_err(driver_error)?;
        // Admit the genuine gather shape before reading any source bytes.
        OriginalMtpEmbedding::native(&table,kind,row_bytes,vocabulary).map_err(driver_error)?;
        let mut source=Vec::new();source.try_reserve_exact(bytes).map_err(|_|Error::InputAllocation)?;
        let read=binding.stream_native_embedding(|chunk|{
            source.len().checked_add(chunk.len()).filter(|end|*end<=bytes)
                .ok_or_else(||std::io::Error::from(std::io::ErrorKind::InvalidData))?;
            source.extend_from_slice(chunk);Ok(())
        });
        read.map_err(|_|Error::InputRead)?;
        if source.len()!=bytes{return Err(Error::InputRead);}
        // One whole native table upload; file read chunks do not create new
        // CUDA copies or synchronization boundaries.
        table.copy_from_owned(source).map_err(driver_error)?;
        Ok(Self{binding:binding.identity(),context,table:Some(std::rc::Rc::new(table)),kind,row_bytes,vocabulary,failed:false})
    }
    pub(in crate::qwen_forward) fn borrow(&self,binding:&ModelBinding,context:&Context<'ctx>)->Result<OriginalMtpEmbedding<'_, 'ctx>>{
        if self.failed||self.context.is_poisoned(){return Err(Error::CudaExecution);}
        if !self.binding.matches(&binding.identity())||!std::ptr::eq(context,self.context){return Err(Error::IdentityMismatch);}
        OriginalMtpEmbedding::native(self.table.as_ref().ok_or(Error::IdentityMismatch)?,self.kind,self.row_bytes,self.vocabulary)
            .map_err(driver_error)
    }
    pub(in crate::qwen_forward) fn allocated_bytes(&self)->usize{self.table.as_ref().map_or(0,|table|table.len())}
    /// Graph resources retain the exact allocation admitted above; neither an
    /// integer address nor a short-lived embedding descriptor owns the table.
    pub(in crate::qwen_forward) fn retain(&self,binding:&ModelBinding,context:&Context<'ctx>)
        ->Result<(std::rc::Rc<DeviceBuffer<'ctx>>,i32,usize,usize)>{
        self.borrow(binding,context)?;
        Ok((std::rc::Rc::clone(self.table.as_ref().ok_or(Error::IdentityMismatch)?),self.kind,self.row_bytes,self.vocabulary))
    }
    pub(in crate::qwen_forward) fn close(mut self)->Result<()>{self.close_inner()}
    fn close_inner(&mut self)->Result<()>{self.failed=true;match self.table.take(){
        Some(table)=>match std::rc::Rc::try_unwrap(table){Ok(table)=>table.release().map_err(driver_error),Err(_)=>Ok(())},None=>Ok(())}}
}
impl Drop for OriginalPromptEmbedding<'_>{fn drop(&mut self){let _=self.close_inner();}}
