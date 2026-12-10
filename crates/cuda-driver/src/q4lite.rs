//! The Qwen4-35B kernel set (`q4_lite`): the modules whose code depends on the model shape. Entry names and parameter
//! lists equal the Flash-Next ones and every other module serves both shapes, so the set is a swap of images. An image
//! is handed out only if it passes its pin, as the sealed and sm_86 images do.

use leleka_model_profile::{GpuGeneration, KernelSet, QWEN4_35B};

/// Length with the terminal NUL, and SHA-256 of the body, in hexadecimal.
type Pin = (usize, &'static str);

struct Row {
    name: &'static str,
    flash_next: &'static str,
    sm120: (Pin, &'static [u8]),
    sm86: (Pin, &'static [u8]),
}

macro_rules! image {
    (stored_nul, $path:expr) => {
        include_str!($path).as_bytes()
    };
    (append_nul, $path:expr) => {
        concat!(include_str!($path), "\0").as_bytes()
    };
}

macro_rules! row {
    ($nul:ident, $name:literal, $flash_next:literal, $sm120:expr, $sm86:expr) => {
        Row {
            name: $name,
            flash_next: $flash_next,
            sm120: ($sm120, image!($nul, concat!("../../ptx-q4lite/", $name, "_q4lite.ptx"))),
            sm86: ($sm86, image!(append_nul, concat!("../../ptx-q4lite-sm86/", $name, "_q4lite.ptx"))),
        }
    };
}
mod rows;

#[cfg(all(test, feature = "cuda-driver"))]
mod gpu_load_tests;

/// The Qwen4-35B image that stands in for a Flash-Next sm_120 image on a device of `generation`; `None` for a module
/// both shapes share.
pub fn q4_lite_image(flash_next: &[u8], generation: GpuGeneration) -> Option<&'static [u8]> {
    let key = hex(crate::qwen_ffi::sha256(body(flash_next)));
    let row = rows::ROWS.iter().find(|row| row.flash_next == key)?;
    pinned(row, generation)
}

/// What the driver is given in place of a swapped image that has no pinned form: not PTX, so the load is refused.
const NO_PINNED_IMAGE: &[u8] = b"no pinned q4_lite image\0";

/// The image `set` loads in place of `flash_next` on a device of compute capability `major.minor`; `None` when the
/// set takes the Flash-Next module.
pub(crate) fn set_image(set: &KernelSet, flash_next: &[u8], major: i32, minor: i32) -> Option<&'static [u8]> {
    if set.id != QWEN4_35B.id {
        return None;
    }
    let key = hex(crate::qwen_ffi::sha256(body(flash_next)));
    let row = rows::ROWS.iter().find(|row| row.flash_next == key)?;
    let image = GpuGeneration::of_compute_capability(major, minor).and_then(|generation| pinned(row, generation));
    Some(image.unwrap_or(NO_PINNED_IMAGE))
}

/// A module only this set has (the low-bit grouped MMQ pair), by kernel name.
pub fn q4_lite_added_module(kernel: &str, generation: GpuGeneration) -> Option<&'static [u8]> {
    pinned(rows::ADDED.iter().find(|row| row.name == kernel)?, generation)
}

fn pinned(row: &Row, generation: GpuGeneration) -> Option<&'static [u8]> {
    let ((len, sha), image) = match generation {
        GpuGeneration::Sm120 => row.sm120,
        GpuGeneration::Sm86 => row.sm86,
    };
    let intact = image.len() == len && image.last() == Some(&0) && hex(crate::qwen_ffi::sha256(body(image))) == sha;
    intact.then_some(image)
}

fn body(image: &[u8]) -> &[u8] {
    let end = image.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
    &image[..end]
}

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use leleka_model_profile::FLASH_NEXT;

    #[test]
    fn only_the_qwen4_set_swaps_and_a_device_without_its_images_gets_no_flash_next_module() {
        let flash = include_bytes!("draft_commit.ptx");
        assert!(set_image(&FLASH_NEXT, flash, 12, 0).is_none());
        assert_eq!(set_image(&QWEN4_35B, flash, 12, 0), q4_lite_image(flash, GpuGeneration::Sm120));
        assert_eq!(set_image(&QWEN4_35B, flash, 8, 6), q4_lite_image(flash, GpuGeneration::Sm86));
        assert_eq!(set_image(&QWEN4_35B, flash, 7, 5), Some(NO_PINNED_IMAGE));
        assert!(set_image(&QWEN4_35B, include_bytes!("draft_commit_qsa.ptx"), 12, 0).is_none());
    }

    #[test]
    fn every_image_of_the_set_passes_its_pin_for_both_generations() {
        assert_eq!((rows::ROWS.len(), rows::ADDED.len()), (26, 3));
        for row in rows::ROWS.iter().chain(&rows::ADDED) {
            for generation in [GpuGeneration::Sm120, GpuGeneration::Sm86] {
                assert!(pinned(row, generation).is_some(), "{} {generation:?}", row.name);
            }
        }
    }

    /// The widths the kernel sources were compiled with, per set, are the ones the binary states.
    #[test]
    fn the_geometry_header_states_the_shapes_of_both_kernel_sets() {
        let header = include_str!("leleka_geometry.cuh");
        let guarded = header.split_once("#if defined(LELEKA_GEOMETRY_Q4_LITE)").unwrap().1;
        let (q4, flash) = guarded.split_once("#else").unwrap();
        for (block, set) in [(flash.split_once("#endif").unwrap().0, FLASH_NEXT), (q4, QWEN4_35B)] {
            let g = set.geometry;
            let widths = [
                ("N_EMBD", g.embedding_length),
                ("N_HEAD", g.attention_heads),
                ("SSM_V_HEADS", g.ssm_value_heads),
                ("HC_LR", g.hc_low_rank),
                ("N_EXPERT", g.expert_count),
                ("N_EXPERT_USED", g.experts_used),
                ("N_FF", g.expert_feed_forward),
            ];
            for (name, value) in widths {
                assert!(block.lines().any(|line| line == format!("#define LK_{name} {value}")), "{} {name}", set.id);
            }
        }
    }

    #[test]
    fn a_flash_next_image_is_swapped_and_a_shared_one_is_not() {
        let flash = include_bytes!("draft_commit.ptx");
        let wide = q4_lite_image(flash, GpuGeneration::Sm120).unwrap();
        assert!(String::from_utf8_lossy(&wide[..4096]).contains(".target sm_120"));
        let narrow = q4_lite_image(flash, GpuGeneration::Sm86).unwrap();
        assert!(String::from_utf8_lossy(&narrow[..4096]).contains(".target sm_86"));
        assert!(q4_lite_image(include_bytes!("draft_commit_qsa.ptx"), GpuGeneration::Sm120).is_none());
    }
}
