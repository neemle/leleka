//! NC4 successor component proof: every original scalar product precedes NC4.
//! Grid-y base4 and T5/63 tails retain actual whole owners; old fixture untouched.
//! Genuine CUDA owners only; this is not a ModelBinding/row publication proof.
use super::*;
struct Comparison {
    name: String,
    expected: Vec<u8>,
    actual: Vec<u8>,
}

/// Every comparison matches; returns the number of finite product words.
fn exact_finite_words(products: Vec<Comparison>) -> usize {
    let mut words = 0;
    for product in products {
        assert_eq!(product.actual, product.expected, "{}", product.name);
        if product.name.starts_with("product") || product.name.starts_with("repeat") {
            for word in product.actual.as_chunks::<4>().0 {
                assert!(f32::from_le_bytes(*word).is_finite(), "{}", product.name);
                words += 1;
            }
        }
    }
    words
}

#[test]
#[ignore = "root-only NC4 GU21/23 source successor, no model or speed proof"]
fn original_first_gu21_gu23_nc4_full_products_tails_refusals_reset_and_cleanup() {
    assert!(std::env::var("LELEKA_STRA172_RUN_GROUPED_GU21_GU23_NC4").is_ok_and(|value| value == "yes"));
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let context = device.create_context(32 * 1024 * 1024).unwrap();
    let mut products = Vec::new();
    let mut refusals = Vec::new();
    let work = numeric(&context, &mut products).and_then(|()| guards(&context, &device, &mut refusals));
    let allocated = context.allocated_bytes();
    let closed = context.close();
    assert_eq!(work, Ok(()));
    assert_eq!(allocated, 0);
    assert_eq!(closed, Ok(()));
    for check in &refusals {
        assert!(*check, "prewrite/numeric/reset guard failed");
    }
    let words = exact_finite_words(products);
    assert_eq!(words, 4_362_240);
    assert_eq!(refusals.len(), 44);
    println!(
        "STRA172_GROUPED_GU21_GU23_NC4 exact_words={words} guards={} \
         formats=21,23 down=20,42 T=1,2,3,4,5,63,64 allocated=0 no_model=true",
        refusals.len()
    );
}

#[path = "grouped_gu21_gu23_nc4_gpu/grouped_upload_run.rs"]
mod grouped_upload_run;
#[allow(unused_imports)]
use grouped_upload_run::down_weights;
#[allow(unused_imports)]
use grouped_upload_run::gu_weights;
#[allow(unused_imports)]
use grouped_upload_run::input;
#[allow(unused_imports)]
use grouped_upload_run::numeric;
#[allow(unused_imports)]
use grouped_upload_run::read;
#[allow(unused_imports)]
use grouped_upload_run::upload;
#[path = "grouped_gu21_gu23_nc4_gpu/guards_fn.rs"]
mod guards_fn;
#[allow(unused_imports)]
use guards_fn::guards;
