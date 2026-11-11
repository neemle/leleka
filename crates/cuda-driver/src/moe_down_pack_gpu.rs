//! New fixed ten-slot D2D admission and exact original-upload byte oracle.
use super::*;
const SOURCE: usize = 10_240;
const DEST: usize = 102_400;
fn upload<'ctx>(ctx: &'ctx Context<'ctx>, bytes: &[u8]) -> DeviceBuffer<'ctx> {
    let mut b = ctx.allocate(bytes.len()).unwrap();
    b.copy_from(bytes).unwrap();
    b
}
fn read(b: &DeviceBuffer<'_>) -> Vec<u8> {
    let mut bytes = vec![0; b.len()];
    b.copy_to(&mut bytes).unwrap();
    bytes
}
fn words(slot: usize, zero: bool) -> Vec<u8> {
    (0..2560)
        .flat_map(|i| {
            let value = if zero {
                if (slot + i).is_multiple_of(2) { -0.0f32 } else { 0. }
            } else {
                (((slot * 17 + i * 3) % 97) as f32 - 48.) / 64.
            };
            value.to_le_bytes()
        })
        .collect()
}
fn sentinel() -> Vec<u8> {
    0xdeadbeefu32.to_le_bytes().repeat(25_600)
}
#[test]
#[ignore = "root schedules one new fixed MoE Down D2D packing proof"]
fn fixed_down_pack_matches_original_upload_and_refuses_before_copy() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let ctx = device.create_context(1024 * 1024).unwrap();
    for zero in [false, true] {
        prove_exact_pack(&ctx, zero);
    }
    prove_pre_copy_refusals(ctx, &device);
    prove_poisoned_context(&device);
    println!(
        "MOE_DOWN_PACK COMPLETE finite_cases=2 exact_words=51200 pre_copy_refusals=11 context_destroy_cleanup=1 \
         allocated=0"
    );
}
fn prove_exact_pack(ctx: &Context<'_>, zero: bool) {
    let expected: Vec<u8> = (0..10).flat_map(|slot| words(slot, zero)).collect();
    let reference = upload(ctx, &expected); // Original host concatenation FIRST.
    let mut staged = sentinel();
    let mut actual = upload(ctx, &staged);
    let mut source = upload(ctx, &words(0, zero));
    let charge = ctx.allocated_bytes();
    for slot in (0..10).rev() {
        let bytes = words(slot, zero);
        source.copy_from(&bytes).unwrap();
        ctx.pack_moe_down_f32(&source, &mut actual, slot as u32).unwrap();
        staged[slot * SOURCE..(slot + 1) * SOURCE].copy_from_slice(&bytes);
        assert_eq!(read(&actual), staged, "fixed slot{slot} must not touch other slots");
        assert_eq!(read(&source), bytes);
        assert_eq!(ctx.allocated_bytes(), charge);
    }
    assert_eq!(read(&actual), read(&reference));
    source.release().unwrap();
    actual.release().unwrap();
    reference.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), 0);
    println!("MOE_DOWN_PACK PAIR zero={zero} exact_words=25600");
}
fn prove_pre_copy_refusals(ctx: Context<'_>, device: &Device<'_>) {
    let source = upload(&ctx, &words(0, false));
    let sentinel = sentinel();
    let mut destination = upload(&ctx, &sentinel);
    let baseline = ctx.allocated_bytes();
    for slot in [10, u32::MAX] {
        assert_eq!(ctx.pack_moe_down_f32(&source, &mut destination, slot), Err(Error::InvalidQwenShape));
        assert_eq!(read(&destination), sentinel);
        assert_eq!(ctx.allocated_bytes(), baseline);
    }
    refuse_malformed_source(&ctx, &mut destination, &sentinel);
    refuse_malformed_destination(&ctx, &source);
    let foreign = refuse_foreign(&ctx, device, (&source, &mut destination), baseline);
    source.release().unwrap();
    destination.release().unwrap();
    assert_eq!(ctx.allocated_bytes(), 0);
    assert_eq!(foreign.allocated_bytes(), 0);
    ctx.close().unwrap();
    foreign.close().unwrap();
}
fn refuse_malformed_source(ctx: &Context<'_>, destination: &mut DeviceBuffer<'_>, sentinel: &[u8]) {
    for len in [SOURCE - 4, SOURCE + 4] {
        let malformed = upload(ctx, &vec![0x27; len]);
        let charge = ctx.allocated_bytes();
        assert_eq!(ctx.pack_moe_down_f32(&malformed, destination, 0), Err(Error::InvalidQwenShape));
        assert_eq!(read(destination), sentinel);
        assert_eq!(ctx.allocated_bytes(), charge);
        malformed.release().unwrap();
    }
}
fn refuse_malformed_destination(ctx: &Context<'_>, source: &DeviceBuffer<'_>) {
    for len in [DEST - 4, DEST + 4] {
        let bytes = vec![0x39; len];
        let mut malformed = upload(ctx, &bytes);
        let charge = ctx.allocated_bytes();
        assert_eq!(ctx.pack_moe_down_f32(source, &mut malformed, 0), Err(Error::InvalidQwenShape));
        assert_eq!(read(&malformed), bytes);
        assert_eq!(ctx.allocated_bytes(), charge);
        malformed.release().unwrap();
    }
}
/// Refusals across contexts; the foreign context is handed back once its own buffers are released.
fn refuse_foreign<'d>(
    ctx: &Context<'_>,
    device: &Device<'d>,
    (source, destination): (&DeviceBuffer<'_>, &mut DeviceBuffer<'_>),
    baseline: usize,
) -> Context<'d> {
    let sentinel = sentinel();
    let foreign = device.create_context(1024 * 1024).unwrap();
    let foreign_source = upload(&foreign, &words(0, false));
    let mut foreign_destination = upload(&foreign, &sentinel);
    assert_eq!(ctx.pack_moe_down_f32(&foreign_source, destination, 0), Err(Error::ContextMismatch));
    assert_eq!(ctx.pack_moe_down_f32(source, &mut foreign_destination, 0), Err(Error::ContextMismatch));
    assert_eq!(foreign.pack_moe_down_f32(source, destination, 0), Err(Error::ContextMismatch));
    assert_eq!(read(destination), sentinel);
    assert_eq!(read(&foreign_destination), sentinel);
    assert_eq!(read(source), words(0, false));
    assert_eq!(ctx.allocated_bytes(), baseline);
    foreign_destination.release().unwrap();
    foreign_source.release().unwrap();
    foreign
}
fn prove_poisoned_context(device: &Device<'_>) {
    // Direct existing poison-policy flag only: no fabricated CUDA failure and
    // never clear it. Raw allocations remain owned by context destruction when
    // the existing poisoned-context buffer-release guard refuses native frees.
    let mut poisoned = device.create_context(1024 * 1024).unwrap();
    let source = upload(&poisoned, &words(0, false));
    let mut destination = upload(&poisoned, &sentinel());
    poisoned.poisoned.set(true);
    assert_eq!(poisoned.pack_moe_down_f32(&source, &mut destination, 0), Err(Error::ContextPoisoned));
    assert_eq!(poisoned.pack_moe_down_f32(&source, &mut destination, 10), Err(Error::ContextPoisoned));
    assert_eq!(poisoned.allocated_bytes(), SOURCE + DEST);
    assert_eq!(source.release(), Err(Error::ContextPoisoned));
    assert_eq!(destination.release(), Err(Error::ContextPoisoned));
    assert!(poisoned.poisoned.get());
    poisoned.destroy().unwrap();
    assert!(poisoned.poisoned.get());
    assert_eq!(poisoned.allocated_bytes(), 0);
    poisoned.close().unwrap();
}
