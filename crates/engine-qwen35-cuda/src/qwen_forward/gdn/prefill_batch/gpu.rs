//! Root-only ignored lifecycle proof of the batched step's persistent owner.
//! The numerical program is proved in the driver (`gdn_native_batch_gpu.rs`)
//! and the chunk adoption in `gdn_chunk_numeric_gpu.rs`; the full model step
//! needs a bound `ModelBinding`, a loaded `DenseWeightCache` and a real
//! adapter, so its qualification is Root's Original17 prefill gate.
use super::{Bf16Profile, EAGER_TOKENS, GdnBatchResources, GdnShape, batch_device_bytes, batch_scratch_bytes};

const FLASH: GdnShape = GdnShape::of(leleka_cuda_driver::FLASH_NEXT.geometry.dims());
use leleka_cuda_driver::Driver;

#[test]
#[ignore = "Root-only GPU lifecycle proof; never run by the source owner"]
fn batch_resources_charge_exactly_scratch_and_status_and_release_everything() {
    assert_eq!(std::env::var("LELEKA_STRA169_RUN_GDN_BATCH_RESOURCES").as_deref(), Ok("yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(512 * 1024 * 1024).unwrap();
    {
        let resources = GdnBatchResources::new(&context, Bf16Profile::HighOnly).unwrap();
        assert_eq!(
            resources.allocated_bytes(),
            batch_scratch_bytes(FLASH)
                + 15 * 4
                + batch_device_bytes(FLASH, EAGER_TOKENS, Bf16Profile::HighOnly).unwrap()
        );
        assert_eq!(context.allocated_bytes(), resources.allocated_bytes());
        resources.close().unwrap();
    }
    assert_eq!(context.allocated_bytes(), 0);
    // A budget that cannot hold scratch plus the unchanged working reserve refuses before any allocation.
    let tight = device.create_context(batch_scratch_bytes(FLASH)).unwrap();
    assert!(GdnBatchResources::new(&tight, Bf16Profile::HighOnly).is_err());
    assert_eq!(tight.allocated_bytes(), 0);
    tight.close().unwrap();
    context.close().unwrap();
}
