//! Tests that a device alias of a mapped host table reads the host bytes, costs no device memory, is not freed when
//! dropped, and works for both the mapped table and the native embed table.

use super::*;

fn payload(bytes: usize) -> Vec<u8> {
    (0..bytes).map(|k| (k as u8).wrapping_mul(7).wrapping_add((k >> 8) as u8)).collect()
}

fn map_payload<'c>(context: &'c crate::Context<'c>, expected: &[u8]) -> MappedAllocation {
    let guard = context.enter().unwrap();
    let mapped = MappedAllocation::new(expected.len());
    guard.finish().unwrap();
    let mut mapped = mapped.unwrap();
    mapped.write(0, expected).unwrap();
    mapped
}

fn alias_over<'c>(context: &'c crate::Context<'c>, handle: crate::ffi::BufferHandle, bytes: usize) -> DeviceBuffer<'c> {
    DeviceBuffer { context, handle: Some(handle), bytes, _thread: std::marker::PhantomData, borrowed: true }
}

fn read_through_the_first_alias(context: &crate::Context<'_>, handle: crate::ffi::BufferHandle, expected: &[u8]) {
    let bytes = expected.len();
    let alias = alias_over(context, handle, bytes);
    assert_eq!(context.allocated_bytes(), 0, "an alias is not charged");
    let mut back = vec![0u8; bytes];
    alias.copy_to(&mut back).unwrap();
    assert!(back == expected, "the device reads the host copy through the alias");
    // dropping or releasing an alias frees nothing: a second alias of the same block still reads it
    drop(alias);
}

fn read_through_a_second_alias(context: &crate::Context<'_>, handle: crate::ffi::BufferHandle, expected: &[u8]) {
    let bytes = expected.len();
    let again = alias_over(context, handle, bytes);
    let mut back = vec![0u8; bytes];
    again.copy_to(&mut back).unwrap();
    assert!(back == expected);
    again.release().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
}

/// Needs any CUDA device: `cargo test -p leleka-cuda-driver --features cuda-driver --lib -- --ignored
/// mapped_table_alias`. The alias `table_alias` returns is exactly a borrowed `DeviceBuffer` over a `cuMemHostAlloc`
/// block's device pointer.
#[test]
#[ignore = "needs a CUDA device"]
fn mapped_table_alias_reads_the_host_bytes_and_costs_no_device_memory() {
    let driver = crate::Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    let bytes = 1360 * 1024;
    let expected = payload(bytes);
    let mut mapped = map_payload(&context, &expected);
    let handle = crate::ffi::BufferHandle::registered_bank_alias(mapped.address(0, bytes).unwrap(), bytes).unwrap();
    read_through_the_first_alias(&context, handle, &expected);
    read_through_a_second_alias(&context, handle, &expected);
    let guard = context.enter().unwrap();
    let closed = mapped.close();
    guard.finish().unwrap();
    closed.unwrap();
}

/// Needs an sm_120 device (the sealed IQ PTX of the head/embedding): run on the 5090 server.
#[test]
#[ignore = "needs an sm_120 CUDA device (sealed PTX)"]
fn native_embed_table_alias_reads_the_same_bytes_and_costs_no_device_memory() {
    let driver = crate::Driver::load().unwrap();
    let context = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    // IQ4_XS (kind 23): 2560 columns are 10 blocks of 136 bytes = 1,360 bytes a row
    let (kind, n, vocab) = (23u32, 2560usize, 1024usize);
    let row = native_head_row_bytes(kind, n).unwrap();
    assert_eq!(row, 1360);
    let expected = payload(row * vocab);
    let embed = context.original_native_embed(kind, n, vocab, &expected).unwrap();
    let charged = context.allocated_bytes();
    let alias = embed.table_alias().unwrap();
    assert_eq!(alias.len(), expected.len());
    assert_eq!(context.allocated_bytes(), charged, "an alias is not charged");
    let mut back = vec![0u8; expected.len()];
    alias.copy_to(&mut back).unwrap();
    assert!(back == expected, "the alias reads the table's bytes");
    // it is a legal prompt-path table of this layout
    crate::OriginalMtpEmbedding::native(&alias, kind as i32, row, vocab).unwrap();
    drop(alias);
    assert_eq!(context.allocated_bytes(), charged);
    embed.close().unwrap();
}
