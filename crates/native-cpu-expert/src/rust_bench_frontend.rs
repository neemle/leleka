//! Literal Linux host control of native_expert_parity.cpp. Registration is a
//! separate unapplied patch. This module never substitutes a CPU result for GPU.
use std::{ffi::{CString,c_char,c_int,c_void}, time::Instant};
use crate::{Error,Result, rust_bench as bench, rust_ggml::{Kind,NativeFormat}, rust_native_general as cpu};
use cpu::NativeActivation;
#[path="rust_bench_gpu.rs"] pub mod gpu;
#[path="rust_bench_model.rs"] mod model;
use gpu::ParityGpu;
unsafe extern "C" {
    static mut stdout: *mut c_void;
    fn setvbuf(stream:*mut c_void,buffer:*mut c_char,mode:c_int,bytes:usize)->c_int;
    fn printf(format:*const c_char,...)->c_int;
    fn setenv(name:*const c_char,value:*const c_char,overwrite:c_int)->c_int;
}
macro_rules! report { ($fmt:literal $(,$arg:expr)* $(,)?) => {{
    // Every format is a static NUL-terminated literal and every variadic value
    // has the exact C default-promoted type named by that format.
    unsafe { printf(concat!($fmt,"\0").as_ptr().cast() $(,$arg)*); }
}}; }
fn numerical<T>(r:Result<T>)->std::result::Result<T,String>{r.map_err(|e|format!("CPU benchmark: {e:?}"))}
fn zeros<T:Default>(n:usize)->Result<Vec<T>>{let mut v=Vec::new();v.try_reserve_exact(n).map_err(|_|Error::Allocation)?;v.resize_with(n,T::default);Ok(v)}
fn refs<const B:usize>(a:&[NativeActivation<B>])->Vec<&NativeActivation<B>>{a.iter().collect()}
fn outputs(v:&mut[f32],width:usize)->Vec<&mut[f32]>{v.chunks_exact_mut(width).collect()}
fn rel(a:&[f32],b:&[f32])->std::result::Result<f64,String>{numerical(bench::relative_l1(a,b))}
fn bits(a:&[f32],b:&[f32])->std::result::Result<usize,String>{numerical(bench::bit_differences(a,b))}
const NT:usize=3;const H:usize=2560;const FF:usize=640;
const NAMES:[&str;43]=["f32","f16","q4_0","q4_1","DEPRECATED","DEPRECATED","q5_0","q5_1","q8_0","q8_1","q2_K","q3_K","q4_K","q5_K","q6_K","q8_K","iq2_xxs","iq2_xs","iq3_xxs","iq1_s","iq4_nl","iq3_s","iq2_s","iq4_xs","i8","i16","i32","i64","f64","iq1_m","bf16","TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking","TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking","TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking","tq1_0","tq2_0","TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking","TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking","TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking","mxfp4","nvfp4","q1_0","q2_0"];
fn name(kind:Kind)->CString{CString::new(NAMES[kind.original_id() as usize]).unwrap()}
fn type_of(n:&str)->i32{NAMES.iter().position(|v|v.eq_ignore_ascii_case(n)).map_or(-1,|v|v as i32)}
fn native_fmt(g:i32,d:i32)->std::result::Result<NativeFormat,String>{
    let gu=Kind::from_original(g).map_err(|_|format!("native experts: ggml-cpu has no dot product for type {g}"))?;
    let down=Kind::from_original(d).map_err(|_|format!("native experts: ggml-cpu has no dot product for type {d}"))?;
    if H%gu.block().0!=0||FF%down.block().0!=0||gu.activation_bytes(H).is_err()||down.activation_bytes(FF).is_err(){return Err("native experts: expert geometry is not whole blocks".into());}
    if gu.activation_bytes(H).unwrap()>4096||down.activation_bytes(FF).unwrap()>1024{return Err("native experts: activation larger than the pool's buffers".into());}
    numerical(NativeFormat::new(gu,down,H,FF))
}
fn dot<const B:usize>(kind:Kind,row:&[u8],a:&NativeActivation<B>,width:usize)->Result<f32>{
    a.check(kind,width)?;
    if !cpu::cpu_avx2_ok()||row.len()!=kind.row_bytes(width)?||a.encoded_bytes()? > B{return Err(Error::Shape);}
    // SAFETY: actual aligned initialized NativeActivation (check() + encoded_bytes() <= B above); no externally cast byte owner.
    Ok(unsafe { crate::rust_ggml::dot_raw(kind,row,width,a.raw()) })
}
fn ggml_rows<const B:usize>(kind:Kind,weights:&[u8],width:usize,acts:&[NativeActivation<B>],out:&mut[f32])->Result<()> {
    let stride=kind.row_bytes(width)?;if weights.len()%stride!=0||out.len()!=acts.len()*(weights.len()/stride){return Err(Error::Shape);}
    let rows=weights.len()/stride;for(t,a)in acts.iter().enumerate(){for r in 0..rows{out[t*rows+r]=dot(kind,&weights[r*stride..(r+1)*stride],a,width)?;}}Ok(())
}
/// Explicit IQ4_NL row kernel on the SAME 1024-byte HQ owners used by down.
fn iq4nl_hq(weights:&[u8],acts:&[NativeActivation<1024>],out:&mut[f32])->Result<()> {
    if !cpu::cpu_avx2_ok()||acts.len()!=NT||weights.len()!=H*Kind::Iq4Nl.row_bytes(FF)?||out.len()!=NT*H{return Err(Error::Shape);}
    for a in acts{a.check(Kind::Iq4Nl,FF)?;}
    // SAFETY (this view): check(Iq4Nl,FF) pinned n == FF == 640, so 20 Q8Zero = 680 B <= the 1024-byte, 64-aligned owner.
    let aa:[&[crate::rust_types::Q8Zero];NT]=std::array::from_fn(|i|unsafe{std::slice::from_raw_parts(acts[i].raw().as_ptr().cast(),FF/32)});
    // SAFETY (iq4nl): cpu_avx2_ok() checked above; each row slice is row_bytes(FF) = 360 B = 20 blocks = aa[t].len().
    for r in 0..H{let mut values=[0.0;NT];unsafe{crate::rust_iq::iq4nl(&weights[r*Kind::Iq4Nl.row_bytes(FF)?..(r+1)*Kind::Iq4Nl.row_bytes(FF)?],&aa,&mut values,false);}for t in 0..NT{out[t*H+r]=values[t];}}Ok(())
}
fn elapsed(start:Instant,iterations:usize)->f64{start.elapsed().as_secs_f64()*1e6/iterations as f64}

fn cpu_blob(f:&NativeFormat,blob:&[u8],x:&[f32],seed:u32)->std::result::Result<(Vec<f32>,usize),String>{
    let mut failures=0usize;let gn=name(f.gu);let dn=name(f.down);
    let mut act:[NativeActivation;NT]=std::array::from_fn(|_|NativeActivation::default());
    let mut hq:[NativeActivation<1024>;NT]=std::array::from_fn(|_|NativeActivation::default());
    let mut ff=numerical(zeros::<f32>(NT*FF))?;
    for k in 0..NT{numerical(act[k].quantize(f.gu,&x[k*H..(k+1)*H]))?;}
    numerical(cpu::native_gu_rows(f,blob,&refs(&act),&mut outputs(&mut ff,FF),0,FF))?;
    if cpu::iq_supported(f.gu){
        let mut gref=numerical(zeros::<f32>(NT*FF))?;numerical(ggml_rows(f.gu,&blob[..f.up_offset],H,&act,&mut gref))?;
        let start=Instant::now();for _ in 0..50{for r in 0..FF{
            std::hint::black_box(numerical(dot(f.gu,&blob[r*f.gu_row..(r+1)*f.gu_row],&act[0],H))?);
            std::hint::black_box(numerical(dot(f.gu,&blob[f.up_offset+r*f.gu_row..f.up_offset+(r+1)*f.gu_row],&act[0],H))?);
        }}let usg=elapsed(start,50);
        for is512 in [true,false]{
            if is512&&!cpu::cpu_avx512_ok(){continue;}let tag=if is512{c"avx512"}else{c"avx2"};
            let mut g=numerical(zeros::<f32>(NT*FF))?;
            numerical(cpu::iq_rows(f.gu,&blob[..f.up_offset],H,&refs(&act),&mut outputs(&mut g,FF),0,FF,is512))?;
            let rg=rel(&g,&gref)?;report!("          %s %s gate rows vs ggml vec_dot: rel %.2e\n",gn.as_ptr(),tag.as_ptr(),rg);
            if rg>1e-5{report!("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n",gn.as_ptr(),tag.as_ptr(),rg);failures+=1;}
            let a1=[&act[0]];let mut f1=[&mut ff[..FF]];
            let start=Instant::now();for _ in 0..50{numerical(cpu::iq_gu_rows(f,blob,&a1,&mut f1,0,FF,is512))?;}let us1=elapsed(start,50);
            let aa=[&act[0],&act[1],&act[2]];let mut views=outputs(&mut ff,FF);
            let start=Instant::now();for _ in 0..50{numerical(cpu::iq_gu_rows(f,blob,&aa,&mut views,0,FF,is512))?;}let usn=elapsed(start,50);
            report!("          gate+up one token one thread: %s %.0f us (%.2f GB/s), ggml %.0f us (%.2f GB/s)\n",tag.as_ptr(),us1,2.0*f.up_offset as f64/us1/1e3,usg,2.0*f.up_offset as f64/usg/1e3);
            report!("          gate+up %d tokens one thread: %s %.0f us vs ggml %d x %.0f us\n",NT as c_int,tag.as_ptr(),usn,NT as c_int,usg);
        }
    }
    // Original quantizes the ff left by the explicit throughput loops, BEFORE
    // re-running GU for width invariance. Do not quantize hq again afterwards.
    for k in 0..NT{numerical(hq[k].quantize(f.down,&ff[k*FF..(k+1)*FF]))?;}
    let mut got=numerical(zeros::<f32>(NT*H))?;
    numerical(cpu::native_down_rows(f,blob,&refs(&hq),&mut outputs(&mut got,H),0,H))?;
    numerical(cpu::native_gu_rows(f,blob,&refs(&act),&mut outputs(&mut ff,FF),0,FF))?;
    let(mut gu_diff,mut dn_diff)=(0usize,0usize);let mut one_ff=numerical(zeros::<f32>(FF))?;let mut one_out=numerical(zeros::<f32>(H))?;
    for k in 0..NT{
        numerical(cpu::native_gu_rows(f,blob,&[&act[k]],&mut [&mut one_ff],0,FF))?;
        gu_diff+=bits(&one_ff,&ff[k*FF..(k+1)*FF])?;
        numerical(cpu::native_down_rows(f,blob,&[&hq[k]],&mut [&mut one_out],0,H))?;
        dn_diff+=bits(&one_out,&got[k*H..(k+1)*H])?;
    }
    report!("          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n",NT as c_int,gu_diff,dn_diff);
    if gu_diff!=0||dn_diff!=0{failures+=1;}
    for role in 0..2{
        let kind=if role==0{f.gu}else{f.down};if !cpu::kq_supported(kind)||(role==0&&kind!=Kind::Q4K){continue;}
        let(width,rows,stride,w)=if role==0{(H,FF,f.gu_row,&blob[..f.up_offset])}else{(FF,H,f.down_row,&blob[f.down_offset..])};
        let mut rng=bench::Mt19937::new(77u32.wrapping_add(seed));let mut normal=bench::NormalFloat::default();
        let mut xs=numerical(zeros::<f32>(width))?;let mut acts:[NativeActivation;8]=std::array::from_fn(|_|NativeActivation::default());
        for a in &mut acts{for v in &mut xs{*v=normal.next(&mut rng);}numerical(a.quantize(kind,&xs))?;}
        let mut reference=numerical(zeros::<f32>(8*rows))?;let mut values=numerical(zeros::<f32>(8*rows))?;
        numerical(ggml_rows(kind,w,width,&acts,&mut reference))?;let mut differ=0usize;
        for nt in 1..=8{numerical(cpu::kq_rows(kind,w,width,&refs(&acts[..nt]),&mut outputs(&mut values[..nt*rows],rows),0,rows))?;for t in 0..nt{differ+=usize::from(bits(&values[t*rows..(t+1)*rows],&reference[t*rows..(t+1)*rows])?!=0);}}
        let aa=[&acts[0],&acts[1],&acts[2],&acts[3]];let mut views=outputs(&mut values[..4*rows],rows);
        let start=Instant::now();for _ in 0..30{numerical(cpu::kq_rows(kind,w,width,&aa,&mut views,0,rows))?;}let usk=elapsed(start,30);
        drop(views);
        let start=Instant::now();for _ in 0..30{for r in 0..rows{for t in 0..4{values[t*rows+r]=numerical(dot(kind,&w[r*stride..(r+1)*stride],&acts[t],width))?;}}}let usg=elapsed(start,30);
        let kn=name(kind);let rn=if role==0{c"gate"}else{c"down"};
        report!("          %s %s rows, AVX2 multi-token vs ggml vec_dot: %zu of 36 token-sets differ in any bit; 4 tokens one thread %.0f us vs ggml %.0f us (%.2fx)\n",kn.as_ptr(),rn.as_ptr(),differ,usk,usg,usg/usk);
        if differ!=0{failures+=1;}
    }
    if f.down==Kind::Q2Zero{
        let mut a:[crate::rust_legacy::PlanarActivation;NT]=std::array::from_fn(|_|crate::rust_legacy::PlanarActivation::default());
        for k in 0..NT{numerical(a[k].quantize_native(&ff[k*FF..(k+1)*FF]))?;}
        let mut alt=numerical(zeros::<f32>(NT*H))?;let aa:Vec<_>=a.iter().collect();
        numerical(cpu::q2_rows(&blob[f.down_offset..],FF,&aa,&mut outputs(&mut alt,H),0,H))?;
        let tag=if cpu::cpu_avx512_ok(){c"AVX-512"}else{c"AVX-2"};
        report!("          q2_0 %s down vs ggml down: rel %.2e\n",tag.as_ptr(),rel(&alt,&got)?);
    }
    if f.down==Kind::Iq4Nl{
        let mut alt=numerical(zeros::<f32>(NT*H))?;let mut reference=numerical(zeros::<f32>(NT*H))?;
        numerical(iq4nl_hq(&blob[f.down_offset..],&hq,&mut alt))?;
        numerical(ggml_rows(f.down,&blob[f.down_offset..],FF,&hq,&mut reference))?;
        let rdn=rel(&alt,&reference)?;report!("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n",rdn);
        if rdn>1e-5{report!("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n",rdn);failures+=1;}
        let start=Instant::now();for _ in 0..50{numerical(iq4nl_hq(&blob[f.down_offset..],&hq,&mut alt))?;}let usn=elapsed(start,50);
        let start=Instant::now();for _ in 0..50{numerical(ggml_rows(f.down,&blob[f.down_offset..],FF,&hq,&mut reference))?;}let usg=elapsed(start,50);
        report!("          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",NT as c_int,usn,(f.bytes-f.down_offset) as f64/usn/1e3,usg,(f.bytes-f.down_offset) as f64/usg/1e3);
    }
    // Keep the Original type name owner alive through all variadic calls.
    drop(dn);Ok((got,failures))
}

fn float_reference(weights:&bench::DequantizedExpert,input:&[f32])->Result<Vec<f32>> {
    if input.len()!=NT*H||weights.gate.len()!=FF*H||weights.up.len()!=FF*H||weights.down.len()!=H*FF{return Err(Error::Shape);}
    let mut out=zeros::<f32>(NT*H)?;
    for t in 0..NT{let mut hidden=zeros::<f32>(FF)?;
        for r in 0..FF{let(mut g,mut u)=(0.0f64,0.0f64);for i in 0..H{g+=weights.gate[r*H+i] as f64*input[t*H+i] as f64;u+=weights.up[r*H+i] as f64*input[t*H+i] as f64;}hidden[r]=(g/(1.0+(-g).exp())*u)as f32;}
        for r in 0..H{let mut value=0.0f64;for i in 0..FF{value+=weights.down[r*FF+i]as f64*hidden[i]as f64;}out[t*H+r]=value as f32;}
    }Ok(out)
}

fn check_blob<G:ParityGpu>(f:&NativeFormat,blob:&[u8],seed:u32,label:&str,gpu:&mut G)->std::result::Result<usize,String>{
    let weights=numerical(bench::dequantize_expert(f,blob))?;
    let x=numerical(bench::check_inputs(seed,NT,H))?;
    let reference=numerical(float_reference(&weights,&x))?;
    let (cpu,mut failures)=cpu_blob(f,blob,&x,seed)?;
    let mut expert=gpu.prepare_expert(f,blob,&x)?;
    let candidate=(||{
        gpu.enqueue_expert(&mut expert)?;let got=gpu.download_expert(&mut expert)?;
        if got.len()!=NT*H{return Err("GPU expert output extent".into());}
        let was=gpu.old_kernels();gpu.set_old_kernels(!was);
        let enqueue=gpu.enqueue_expert(&mut expert);gpu.set_old_kernels(was);enqueue?;
        let old=gpu.download_expert(&mut expert)?;let same=bits(&old,&got)?==0;
        report!("          gpu decode-once vs per-entry kernels: %s\n",if same{c"bitwise equal"}else{c"MISMATCH"}.as_ptr());
        if !same{failures+=1;}
        let(mut dqerr,mut differ,mut hdiffer)=(0.0f64,0usize,0usize);
        for (role,want) in [&weights.gate,&weights.up,&weights.down].iter().enumerate(){
            let(dq,dh)=gpu.dequantize_expert_role(&expert,role)?;
            if dq.len()!=FF*H||dh.len()!=FF*H{return Err("GPU dequant output extent".into());}
            // std::max(old, value) preserves old on NaN (not f64::max policy).
            let e=rel(&dq,want)?;if dqerr<e{dqerr=e;}differ+=bits(&dq,want)?;
            if !cpu::cpu_avx2_ok(){return Err("CPU FP16 conversion unsupported".into());}
            // SAFETY (to_half below): cpu_avx2_ok() (F16C) checked on the previous line.
            for(v,h)in dq.iter().zip(dh){hdiffer+=usize::from(h!=unsafe{crate::rust_simd::to_half(*v)});}
        }
        let tk:Vec<i32>=(0..FF).map(|r|(FF-1-r) as i32).collect();let emb=gpu.embed_expert_gate(&expert,&tk)?;
        if emb.len()!=FF*H{return Err("GPU embedding output extent".into());}let mut embdiff=0usize;
        for r in 0..FF{embdiff+=usize::from(bits(&emb[r*H..(r+1)*H],&weights.gate[(FF-1-r)*H..(FF-r)*H])?!=0);}
        report!("          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit; fp16 of it: %zu differ; embedding rows: %zu of %lld differ\n",dqerr,differ,(3*FF*H) as i64,hdiffer,embdiff,FF as i64);
        if !(dqerr<1e-6)||hdiffer!=0||(f.gu==Kind::Q8Zero&&f.down==Kind::Q8Zero&&(differ!=0||embdiff!=0)){failures+=1;}
        Ok(got)
    })();
    let close=gpu.release_expert(expert);
    let got=match(candidate,close){(Err(e),_)=>return Err(e),(Ok(_),Err(e))=>return Err(e),(Ok(v),Ok(()))=>v};
    let(ec,eg,ecg)=(rel(&cpu,&reference)?,rel(&got,&reference)?,rel(&cpu,&got)?);
    let ok=ec<3e-2&&eg<3e-2&&ec.is_finite()&&eg.is_finite();let label=CString::new(label).map_err(|_|"benchmark label contains NUL")?;let gn=name(f.gu);let dn=name(f.down);
    report!("%-9s %-8s/%-7s blob %8zu  cpu rel %.2e  gpu rel %.2e  cpu-gpu %.2e  %s\n",label.as_ptr(),gn.as_ptr(),dn.as_ptr(),f.bytes,ec,eg,ecg,if ok{c"ok"}else{c"FAIL"}.as_ptr());
    Ok(failures+usize::from(!ok))
}

#[repr(C,align(64))] struct Q81Owner([u8;720]);
fn check_q5_one<G:ParityGpu>(gpu:&mut G)->std::result::Result<usize,String>{
    let case=numerical(bench::q5_one_min_case())?;
    let(got,raw)=gpu.q5_one_min(&case.weights,&case.input)?;
    if got.len()!=64||raw.len()!=720{return Err("Q5_1 GPU product extent".into());}
    if !cpu::cpu_avx2_ok(){return Err("Q5_1 CPU unsupported".into());}
    let mut stored=Q81Owner([0;720]);stored.0.copy_from_slice(&raw);let mut summed=Q81Owner(stored.0);
    let mut shift=0.0f64;
    // SAFETY (the half/to_half calls in this loop): cpu_avx2_ok() (F16C) was checked at the top of this function.
    for b in summed.0.chunks_exact_mut(36){
        let d=u16::from_le_bytes([b[0],b[1]]);let s=u16::from_le_bytes([b[2],b[3]]);
        let sum=b[4..].iter().map(|v|*v as i8 as i32).sum::<i32>();
        let dd=unsafe{crate::rust_simd::half(d)};let ss=unsafe{crate::rust_simd::half(s)};
        let e=(ss-dd*sum as f32).abs() as f64;if shift<e{shift=e;}
        b[2..4].copy_from_slice(&unsafe{crate::rust_simd::to_half(dd*sum as f32)}.to_le_bytes());
    }
    let mut want=numerical(zeros::<f32>(64))?;let mut original=numerical(zeros::<f32>(64))?;
    let stride=numerical(Kind::Q5One.row_bytes(640))?;
    // SAFETY (dot_raw): `row` is one Q5_1 row (stride = row_bytes(640)); `summed.0`/`stored.0` are 720-byte, 64-aligned Q81Owner = 20 Q8One blocks.
    for r in 0..64{let row=&case.weights[r*stride..(r+1)*stride];unsafe{
        want[r]=crate::rust_ggml::dot_raw(Kind::Q5One,row,640,&summed.0);
        original[r]=crate::rust_ggml::dot_raw(Kind::Q5One,row,640,&stored.0);
    }}
    let(eq,es)=(rel(&got,&want)?,rel(&got,&original)?);let ok=eq<1e-3&&es>10.0*eq&&shift>0.0;
    report!("q5_1 min   row 0: GPU %.6g, ggml-cpu (quantized sum) %.6g, (stored sum) %.6g\n",got[0] as f64,want[0] as f64,original[0] as f64);
    report!("q5_1 min   GPU vs ggml-cpu with s = d*sum(q): rel %.2e; vs s = sum(x) (llama.cpp CUDA's): rel %.2e (largest per-block sum shift %.3g)  %s\n",eq,es,shift,if ok{c"ok"}else{c"FAIL"}.as_ptr());
    Ok(usize::from(!ok))
}
fn check_bf16<G:ParityGpu>(gpu:&mut G)->std::result::Result<usize,String>{
    if !gpu.embed_type_supported(30)||gpu.iq_supported(30)||gpu.row_bytes(30,H)!=H*2{report!("bf16 embedding: type support / row bytes wrong\n");return Ok(1);}
    let mut rng=bench::Mt19937::new(290);let mut table=numerical(zeros::<u16>(61*H))?;
    for v in &mut table{loop{*v=(rng.next_u32()&0xffff)as u16;if !(*v&0x7f80==0x7f80&&*v&0x7f!=0){break;}}}
    let ids:Vec<i32>=(0..97).map(|_|(rng.next_u32()%61)as i32).collect();let(gathered,dequant)=gpu.bf16_embedding(&table,&ids)?;
    if gathered.len()!=97*H||dequant.len()!=table.len(){return Err("BF16 GPU products extent".into());}
    let mut rows=0usize;for(r,&id)in ids.iter().enumerate(){for d in 0..H{if gathered[r*H+d].to_bits()!=(table[id as usize*H+d]as u32)<<16{rows+=1;break;}}}
    let values=dequant.iter().zip(&table).filter(|(f,b)|f.to_bits()!=(**b as u32)<<16).count();
    report!("bf16 embedding: %lld gathered rows, %zu differ; dequant of %lld values, %zu differ in any bit\n",97i64,rows,(61*H)as i64,values);
    Ok(usize::from(rows!=0||values!=0))
}
const USAGE:&str="usage: native_expert_parity <shard.gguf> [layer ...]\n       native_expert_parity --synthetic GU/DOWN ...   (ggml type names, e.g. q4_K/q5_1)\n       native_expert_parity --q5_1-min\n       native_expert_parity --bf16-embd\n";
/// # Safety
/// Call ONLY at process entry before any thread or native CPU dispatch exists:
/// Original's absent-only setenv occurs here, before the actual stream factory.
/// `create_gpu` must create an actual stream and bind the declared owned methods.
pub unsafe fn run<G:ParityGpu>(args:&[String],create_gpu:impl FnOnce()->std::result::Result<G,String>)->i32{
    // SAFETY: `stdout` is glibc's FILE* global, read by value; unbuffering it before any output is the documented single-threaded entry.
    unsafe{setvbuf(stdout,std::ptr::null_mut(),2,0);}
    if args.len()<2{eprint!("{USAGE}");return 2;}
    // SAFETY: NUL-terminated literals; setenv races with other threads' getenv, so this relies on this fn's contract (process entry);
    // rust_bench_cuda::main sets the variable first, so the branch is dead there (see its SAFETY note).
    if std::env::var_os("STRATA_IQ_MT_MIN").is_none(){if unsafe{setenv(c"STRATA_IQ_MT_MIN".as_ptr(),c"1".as_ptr(),1)}!=0{eprintln!("native_expert_parity: setenv failed");return 1;}}
    let mut gpu=match create_gpu(){Ok(g)=>g,Err(e)=>{eprintln!("native_expert_parity: {e}");return 1;}};
    let result=run_modes(args,&mut gpu);let close=gpu.close();
    match(result,close){(Err(e),_)|(Ok(_),Err(e))=>{eprintln!("native_expert_parity: {e}");1},(Ok(failures),Ok(()))=>{report!("native_expert_parity: %d failures\n",failures as c_int);i32::from(failures!=0)}}
}
fn run_modes<G:ParityGpu>(args:&[String],gpu:&mut G)->std::result::Result<usize,String>{
    match args[1].as_str(){
        "--q5_1-min"=>check_q5_one(gpu),"--bf16-embd"=>check_bf16(gpu),
        "--synthetic"=>{let mut failures=0;for(i,arg)in args.iter().enumerate().skip(2){
            let(gu,dn)=arg.split_once('/').map_or((-1,-1),|(g,d)|(type_of(g),type_of(d)));
            let format=if gu<0||dn<0{Err(String::new())}else{native_fmt(gu,dn)};
            let f=match format{Ok(f)if gpu::expert_supported(f.gu,f.down,H,FF)=>f,Ok(_)=>{let arg=CString::new(arg.as_str()).map_err(|_|"argument contains NUL")?;report!("%s: not a pair the GPU expert kernels take\n",arg.as_ptr());failures+=1;continue;},Err(e)=>{let arg=CString::new(arg.as_str()).map_err(|_|"argument contains NUL")?;let err=CString::new(if e.is_empty(){"not a pair the GPU expert kernels take".into()}else{e}).unwrap();report!("%s: %s\n",arg.as_ptr(),err.as_ptr());failures+=1;continue;}};
            let blob=numerical(bench::synthetic_blob(&f,i as u32))?;failures+=check_blob(&f,&blob,i as u32,"synthetic",gpu)?;
        }Ok(failures)},
        path=>{let model=model::Model::open(path)?;let layers=if args.len()==2{vec![0,1,2,3,20,47]}else{args[2..].iter().map(|v|crate::rust_simd::atoi(v)).collect()};let mut failures=0;
            for layer in layers{let Some((g,d))=model.kinds(layer)else{report!("layer %d: no expert tensors\n",layer as c_int);failures+=1;continue;};
                let f=match native_fmt(g,d){Ok(f)=>f,Err(e)=>{let err=CString::new(e).unwrap();report!("layer %d: %s\n",layer as c_int,err.as_ptr());failures+=1;continue;}};
                let blob=model.expert(layer,&f)?;failures+=check_blob(&f,&blob,layer as u32,&format!("layer {layer}"),gpu)?;
            }Ok(failures)}
    }
}
/// Explicit executable linkage refusal until Root supplies a genuine driver
/// stream factory. No benchmark check, failure count or GPU value is invented.
pub fn unbound_main()->i32{
    let args:Vec<String>=std::env::args().collect();
    if args.len()<2{eprint!("{USAGE}");2}else{eprintln!("native_expert_parity: source-unresolved genuine CUDA ParityGpu binding; no benchmark executed");1}
}
