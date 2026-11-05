//! The KAR level stager reads the same packet through the WeightSource port as from a plain slice.
//! Compiled as a child of `kar_levels`, next to the helpers of its own tests.
use super::tests::{EXPERT, archive, finite_image, uniform};
use super::*;
use crate::weight_source::{MemWeightSource, WeightRange};

#[test]
fn stager_reads_the_same_packet_through_the_weight_source_port() {
    let base = archive(1, &[(EXPERT, &[64, 32, 4], 32, 4, 2, 4)]);
    let image = finite_image(&base, 5);
    let policy = LevelPolicy {
        base: uniform(4),
        overlay: uniform(4),
    };
    let selector = KarLevelSelector::new(base, None, policy).unwrap();
    let rows = selector.resolve(EXPERT).unwrap().expert(3, 1).unwrap();
    let plan = &rows.window.plan;
    let whole = MemWeightSource::from_vec(image.clone());
    assert_eq!(
        stage_window(&WeightRange(&whole), plan),
        stage_window(image.as_slice(), plan)
    );
    let short = MemWeightSource::from_vec(image[..2000].to_vec());
    assert_eq!(
        stage_window(&WeightRange(&short), plan),
        Err(KarLevelsError::Read)
    );
}
