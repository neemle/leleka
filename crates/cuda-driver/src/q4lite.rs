//! The Qwen4-35B kernel set (`q4_lite`): the modules whose code depends on the model shape. Entry names and parameter
//! lists equal the Flash-Next ones and every other module serves both shapes, so the set is a swap of images. An image
//! is handed out only if it passes its pin, as the sealed and sm_86 images do.

use leleka_model_profile::GpuGeneration;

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

/// The Qwen4-35B image that stands in for a Flash-Next sm_120 image on a device of `generation`; `None` for a module
/// both shapes share.
pub fn q4_lite_image(flash_next: &[u8], generation: GpuGeneration) -> Option<&'static [u8]> {
    let key = hex(crate::qwen_ffi::sha256(body(flash_next)));
    let row = rows::ROWS.iter().find(|row| row.flash_next == key)?;
    pinned(row, generation)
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

    #[test]
    fn every_image_of_the_set_passes_its_pin_for_both_generations() {
        assert_eq!(rows::ROWS.len(), 24);
        for row in &rows::ROWS {
            for generation in [GpuGeneration::Sm120, GpuGeneration::Sm86] {
                assert!(pinned(row, generation).is_some(), "{} {generation:?}", row.name);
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
