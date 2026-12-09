use super::{q4_lite_added_module, rows, set_image};
use crate::Driver;
use crate::qsa_prompt_attention_ffi::Module;
use crate::serving_context::ServingContext;
use leleka_model_profile::{GpuGeneration, QWEN4_35B};
use std::ffi::{CStr, CString};

fn entries(image: &[u8]) -> Vec<&'static CStr> {
    let text = String::from_utf8_lossy(image);
    let declared = text.match_indices(".entry ").map(|(at, found)| &text[at + found.len()..]);
    let names = declared.filter_map(|rest| rest.split_once('(')).map(|(name, _)| name.trim());
    names.map(|name| &*Box::leak(CString::new(name).unwrap().into_boxed_c_str())).collect()
}

fn flash_next_image(name: &str) -> &'static [u8] {
    let path = format!("{}/src/{name}.ptx", env!("CARGO_MANIFEST_DIR"));
    let mut bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{path}: {error}"));
    while bytes.last() == Some(&0) {
        bytes.pop();
    }
    bytes.push(0);
    bytes.leak()
}

fn load_all_entries(name: &str, image: &'static [u8], wanted: Vec<&'static CStr>) -> usize {
    assert!(!wanted.is_empty(), "{name}: no entry declared");
    let count = wanted.len();
    let module = Module::load(image, wanted.leak()).unwrap_or_else(|error| panic!("{name}: {error:?}"));
    module.close().unwrap();
    count
}

fn load_swapped(name: &str) -> usize {
    let flash = flash_next_image(name);
    let swapped = set_image(&QWEN4_35B, flash, 12, 0).unwrap_or_else(|| panic!("{name}: not swapped"));
    let mut wanted = entries(flash);
    wanted.extend(entries(swapped));
    wanted.sort();
    wanted.dedup();
    load_all_entries(name, flash, wanted)
}

fn load_added(name: &str) -> usize {
    let image = q4_lite_added_module(name, GpuGeneration::Sm120).unwrap();
    load_all_entries(name, image, entries(image))
}

#[test]
#[ignore = "needs a CUDA device of compute capability 12.0"]
fn every_q4lite_module_loads_on_the_device_with_the_flash_next_entries_and_its_own() {
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let serving = ServingContext::trained().with_kernel_set(&QWEN4_35B);
    let context = device.create_context_serving(1 << 30, serving).unwrap();
    let guard = context.enter().unwrap();
    for row in &rows::ROWS {
        println!("q4_lite {}: {} entries resolved", row.name, load_swapped(row.name));
    }
    for row in &rows::ADDED {
        println!("q4_lite {}: {} entries resolved", row.name, load_added(row.name));
    }
    guard.finish().unwrap();
}
