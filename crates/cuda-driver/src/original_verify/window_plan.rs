//! Pure Verifier window schedule (verify.cpp `record_window` ordering, `run`
//! ring numbers and group bounds). No driver object: this is the order the
//! recorded graph, the doorbell loop in `OriginalVerifier::run` and the CPU
//! pool callbacks must all agree on.
//!
//! Plan v0.3 P6 (split window): with two groups A=[0,ceil(T/2)) and B=rest the
//! stream is
//!
//! ```text
//! pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//! ```
//!
//! so the CPU computes A's experts of layer l while the GPU runs B's mixer and
//! router of layer l. Every token's arithmetic is unchanged.

/// Capacity of the per-layer tables of the window: the most layers of any compiled shape. A window runs
/// `OriginalVerifyGeometry::layers` of them (no layer split: single-GPU target).
pub const WINDOW_LAYERS: usize = leleka_model_profile::MAX_LAYERS as usize;
/// QSA layers are every fourth layer starting at 3; the rest are GDN. Every compiled model has this interval (checked
/// against the profile by the test `layer_kinds_agree_with_every_kernel_set`).
pub const fn is_qsa_layer(layer: usize) -> bool {
    layer % 4 == 3
}
/// Index of a GDN layer among the GDN layers of the model (`None` for a QSA layer).
pub const fn gdn_index(layer: usize) -> Option<usize> {
    if is_qsa_layer(layer) { None } else { Some(layer - layer / 4) }
}
/// Index of a QSA layer among the QSA layers of the model (`None` for a GDN layer).
pub const fn qsa_index(layer: usize) -> Option<usize> {
    if is_qsa_layer(layer) { Some(layer / 4) } else { None }
}

/// Layer index of QSA layer `q` among all layers (the inverse of `qsa_index`).
pub const fn qsa_layer(q: usize) -> usize {
    q * 4 + 3
}

/// Groups of a T-token window: split windows of at least two rows use two.
pub const fn window_groups(t: usize, split: bool) -> usize {
    if split && t >= 2 { 2 } else { 1 }
}
/// Row range `[tb, te)` of group `grp` (`tb_`/`te_` of `record_window`).
pub const fn group_rows(t: usize, groups: usize, grp: usize) -> (usize, usize) {
    let tb = if grp == 0 { 0 } else { t.div_ceil(2) };
    let te = if grp == 1 || groups == 1 { t } else { t.div_ceil(2) };
    (tb, te)
}
/// Doorbell / flag ring of `(layer, group)`; `run` waits for the same value
/// (`want = k + 1`, `k = layer * groups + group`). Layer 0 is the first layer.
pub const fn ring(layer: usize, groups: usize, grp: usize) -> u32 {
    (layer * groups + grp + 1) as u32
}
/// Total doorbell rings of a window.
pub const fn window_rings(layers: usize, groups: usize) -> usize {
    layers * groups
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Everything up to the ring: hc read, mixer, out-projection, FFN read,
    /// router, doorbell, shared expert, activation quantization.
    Pre,
    /// Plan wait, VRAM/PCIe expert groups, CPU wait, hit add, combine.
    Post,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub phase: Phase,
    pub layer: usize,
    pub group: usize,
}
/// The recorded order of `pre`/`post` over all layers and groups.
pub fn schedule(groups: usize, layers: usize) -> Vec<Step> {
    let mut steps = Vec::with_capacity(2 * groups * layers);
    for group in 0..groups {
        steps.push(Step { phase: Phase::Pre, layer: 0, group });
    }
    for layer in 0..layers {
        for group in 0..groups {
            steps.push(Step { phase: Phase::Post, layer, group });
            if layer + 1 < layers {
                steps.push(Step { phase: Phase::Pre, layer: layer + 1, group });
            }
        }
    }
    steps
}

/// Staging blobs per window group: a split window halves the 16 staged blobs.
pub const STAGING_BLOBS: usize = 16;
/// `staging_blobs` is the window's staging (`OriginalVerifyGeometry::staging_blobs`; `STAGING_BLOBS` for Flash-Next).
pub const fn staging_blobs_per_group(groups: usize, staging_blobs: usize) -> usize {
    if groups == 2 { staging_blobs / 2 } else { staging_blobs }
}

/// Word offsets (int32 units) inside ONE group's GPU plan block, exactly the
/// `counts | start | dst | tok | pad | ptr | ptr2 | start2` carve of
/// `Verifier::init` for `capx = max_t * k` entries. `ptr`/`ptr2` are u64 arrays
/// (two words per entry); counts[0] is the VRAM group count, [1] the number of
/// GPU hit entries (the `p_counts + 1` of `copy_rows_from_mapped`), [2] the PCIe
/// group count (`p_counts + 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanLayout {
    pub counts: usize,
    pub start: usize,
    pub dst: usize,
    pub tok: usize,
    pub ptr: usize,
    pub ptr2: usize,
    pub start2: usize,
    /// int32 words of the block as staged from mapped host memory.
    pub words: usize,
}
impl PlanLayout {
    pub const fn new(capx: usize) -> Self {
        let start = 4;
        let dst = start + capx + 1;
        let tok = dst + capx;
        let ptr = (4 + (capx + 1) + 2 * capx + 1) & !1;
        let ptr2 = ptr + 2 * capx;
        let start2 = ptr + 4 * capx;
        Self { counts: 0, start, dst, tok, ptr, ptr2, start2, words: start2 + capx + 2 }
    }
    /// Distance in words between two groups' device copies (`plan_i32 + 16`).
    pub const fn device_stride(&self) -> usize {
        self.words + 16
    }
    /// Distance in words between two groups' mapped blocks (`plan_i32`).
    pub const fn mapped_stride(&self) -> usize {
        self.words
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_kinds_follow_the_qwen_pattern() {
        let qsa: Vec<usize> = (0..WINDOW_LAYERS).filter(|&l| is_qsa_layer(l)).collect();
        assert_eq!(qsa, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]);
        let gdn: Vec<usize> = (0..WINDOW_LAYERS).filter_map(gdn_index).collect();
        assert_eq!(gdn, (0..36).collect::<Vec<_>>(), "GDN indices are dense and ordered");
        let q: Vec<usize> = (0..WINDOW_LAYERS).filter_map(qsa_index).collect();
        assert_eq!(q, (0..12).collect::<Vec<_>>());
        assert!((0..12).all(|i| qsa_index(qsa_layer(i)) == Some(i)));
        assert_eq!((gdn_index(4), gdn_index(3), qsa_index(3), qsa_index(4)), (Some(3), None, Some(0), None));
    }

    #[test]
    fn layer_kinds_agree_with_every_kernel_set() {
        let counts: Vec<_> = leleka_model_profile::KERNEL_SETS
            .iter()
            .map(|set| {
                let (g, d) = (&set.geometry, set.geometry.dims());
                let layers = d.layers;
                assert!((0..layers).all(|l| is_qsa_layer(l) == g.is_full_attention(l as u32)), "{}", set.id);
                assert_eq!((0..layers).filter_map(qsa_index).count(), d.qsa_layers(), "{}", set.id);
                assert_eq!((0..layers).filter_map(gdn_index).count(), d.gdn_layers(), "{}", set.id);
                assert_eq!((0..d.qsa_layers()).map(qsa_layer).next_back(), Some(layers - 1), "{}", set.id);
                (d.gdn_layers(), d.qsa_layers(), d.layers)
            })
            .collect();
        assert_eq!(counts, [(36, 12, 48), (30, 10, 40)], "Flash-Next, then Qwen4-35B");
    }

    #[test]
    fn groups_and_row_bounds_match_record_window() {
        assert_eq!(window_groups(1, true), 1);
        assert_eq!(window_groups(2, true), 2);
        assert_eq!(window_groups(8, false), 1);
        for t in 1..=8usize {
            // one group covers everything
            assert_eq!(group_rows(t, 1, 0), (0, t));
            if t >= 2 {
                let (a0, a1) = group_rows(t, 2, 0);
                let (b0, b1) = group_rows(t, 2, 1);
                assert_eq!((a0, b1), (0, t));
                assert_eq!(a1, b0, "the groups tile the window without a gap");
                assert_eq!(a1, t.div_ceil(2), "group A takes the larger half");
            }
        }
        assert_eq!(group_rows(5, 2, 0), (0, 3));
        assert_eq!(group_rows(5, 2, 1), (3, 5));
        assert_eq!(group_rows(2, 2, 1), (1, 2));
    }

    #[test]
    fn rings_are_one_based_layer_major_and_match_the_run_loop() {
        assert_eq!(ring(0, 1, 0), 1);
        assert_eq!(ring(47, 1, 0), 48);
        assert_eq!(ring(0, 2, 0), 1);
        assert_eq!(ring(0, 2, 1), 2);
        assert_eq!(ring(47, 2, 1), 96);
        assert_eq!(window_rings(48, 2), 96);
        assert_eq!(window_rings(40, 2), 80);
        // run's k -> (layer, group) mapping produces exactly these rings
        for groups in [1usize, 2] {
            for k in 0..window_rings(WINDOW_LAYERS, groups) {
                assert_eq!(ring(k / groups, groups, k % groups) as usize, k + 1);
            }
        }
    }

    #[test]
    fn single_group_schedule_alternates_pre_post_per_layer() {
        let s = schedule(1, 3);
        let kinds: Vec<(Phase, usize)> = s.iter().map(|x| (x.phase, x.layer)).collect();
        assert_eq!(
            kinds,
            [(Phase::Pre, 0), (Phase::Post, 0), (Phase::Pre, 1), (Phase::Post, 1), (Phase::Pre, 2), (Phase::Post, 2)]
        );
    }

    #[test]
    fn split_schedule_pipelines_cpu_experts_of_one_group_with_gpu_work_of_the_other() {
        let s = schedule(2, 3);
        let text: Vec<String> = s
            .iter()
            .map(|x| {
                format!("{}{}{}", if x.phase == Phase::Pre { "pre" } else { "post" }, x.layer, ['A', 'B'][x.group])
            })
            .collect();
        assert_eq!(
            text,
            [
                "pre0A", "pre0B", "post0A", "pre1A", "post0B", "pre1B", "post1A", "pre2A", "post1B", "pre2B", "post2A",
                "post2B"
            ]
        );
        // B's mixer of layer l never precedes A's mixer of the same layer, and no group's post
        // precedes its own pre
        for l in 0..3 {
            for g in 0..2 {
                let pre = s.iter().position(|x| *x == Step { phase: Phase::Pre, layer: l, group: g }).unwrap();
                let post = s.iter().position(|x| *x == Step { phase: Phase::Post, layer: l, group: g }).unwrap();
                assert!(pre < post);
            }
            let a = s.iter().position(|x| *x == Step { phase: Phase::Pre, layer: l, group: 0 }).unwrap();
            let b = s.iter().position(|x| *x == Step { phase: Phase::Pre, layer: l, group: 1 }).unwrap();
            assert!(a < b);
        }
    }

    #[test]
    fn full_window_schedule_covers_every_layer_and_group_once() {
        for groups in [1usize, 2] {
            let s = schedule(groups, WINDOW_LAYERS);
            assert_eq!(s.len(), 2 * groups * WINDOW_LAYERS);
            for l in 0..WINDOW_LAYERS {
                for g in 0..groups {
                    for p in [Phase::Pre, Phase::Post] {
                        assert_eq!(s.iter().filter(|x| **x == Step { phase: p, layer: l, group: g }).count(), 1);
                    }
                }
            }
            // the doorbell rings come out in order as the stream reaches each post
            let posts: Vec<u32> =
                s.iter().filter(|x| x.phase == Phase::Post).map(|x| ring(x.layer, groups, x.group)).collect();
            assert_eq!(posts, (1..=window_rings(WINDOW_LAYERS, groups) as u32).collect::<Vec<_>>());
            // and the GPU rings the host in the same order from the pre side (one doorbell per pre)
            let pres: Vec<u32> =
                s.iter().filter(|x| x.phase == Phase::Pre).map(|x| ring(x.layer, groups, x.group)).collect();
            assert_eq!(pres, posts);
        }
    }

    #[test]
    fn plan_block_matches_the_init_carve_for_every_window_size() {
        // the same arithmetic as the driver layout (`OriginalVerifyLayout::new`)
        for t in 2..=8usize {
            let cap = t * 10;
            let l = PlanLayout::new(cap);
            let ptr_off = (4 + (cap + 1) + cap + cap + 1) & !1;
            assert_eq!(l.ptr, ptr_off);
            assert_eq!(l.words, ptr_off + 4 * cap + (cap + 2));
            assert_eq!(l.ptr % 2, 0, "the u64 arrays are 8-byte aligned");
            assert_eq!((l.counts, l.start, l.dst), (0, 4, 4 + cap + 1));
            assert_eq!(l.tok, l.dst + cap);
            assert!(l.tok + cap <= l.ptr, "the int tables end before the pointer arrays");
            assert_eq!(l.ptr2, l.ptr + 2 * cap);
            assert_eq!(l.start2, l.ptr + 4 * cap);
            assert_eq!(l.device_stride(), l.words + 16);
            assert_eq!(l.mapped_stride(), l.words);
        }
    }

    #[test]
    fn plan_layout_agrees_with_the_real_arena_and_mapped_carve_for_every_max_t() {
        // not the same arithmetic twice: the real `OriginalVerifyLayout` (arena span, mapped bytes, plan_i32)
        for max_t in 2..=8usize {
            let mut g = super::super::kernels::test_geometry();
            g.max_t = max_t;
            let layout = super::super::layout::OriginalVerifyLayout::new(g).unwrap();
            let plan = PlanLayout::new(max_t * g.k);
            assert_eq!(plan.words, layout.plan_i32, "max_t {max_t}");
            // two device copies, each `words + 16` int32 apart
            assert_eq!(layout.span("plan").unwrap().bytes, 2 * plan.device_stride() * 4);
            // two mapped blocks of `words` int32 plus the 64 spare bytes of Original
            assert_eq!(layout.mapped_bytes[14], 2 * plan.mapped_stride() * 4 + 64);
            // the second group's blocks keep the u64 pointer arrays 8-byte aligned
            assert_eq!((plan.device_stride() * 4) % 8, 0);
            assert_eq!((plan.mapped_stride() * 4) % 8, 0);
            assert_eq!(plan.start2 + max_t * g.k + 2, plan.words, "start2 is the last table");
        }
    }

    #[test]
    fn schedule_is_a_valid_stream_order_for_the_split_hazards() {
        // Every hazard of the overlapped order, for every layer count: a group's pre needs its own previous
        // post (the residual rows), B's mixer needs A's mixer of the same layer (K/V append, GDN history), and
        // the doorbell the host serves next is always the one the stream reaches next.
        for layers in 1..=WINDOW_LAYERS {
            let s = schedule(2, layers);
            let at = |phase, layer, group| s.iter().position(|x| *x == Step { phase, layer, group }).unwrap();
            for l in 0..layers {
                assert!(at(Phase::Pre, l, 0) < at(Phase::Pre, l, 1));
                for g in 0..2 {
                    assert!(at(Phase::Pre, l, g) < at(Phase::Post, l, g));
                    if l + 1 < layers {
                        assert!(at(Phase::Post, l, g) < at(Phase::Pre, l + 1, g));
                        // layer l+1 of A may overlap B's experts of layer l, never B's mixer of layer l+1 before A's
                        assert!(at(Phase::Pre, l + 1, 0) < at(Phase::Pre, l + 1, 1));
                    }
                }
                // the CPU serves A of layer l while the GPU computes B's mixer of layer l (the point of the split)
                assert!(at(Phase::Pre, l, 1) < at(Phase::Post, l, 0));
            }
            // each pre rings once, in the order the host serves
            let rings: Vec<u32> =
                s.iter().filter(|x| x.phase == Phase::Pre).map(|x| ring(x.layer, 2, x.group)).collect();
            assert_eq!(rings, (1..=2 * layers as u32).collect::<Vec<_>>());
        }
    }

    #[test]
    fn staging_is_split_between_the_two_groups() {
        assert_eq!(staging_blobs_per_group(1, STAGING_BLOBS), 16);
        assert_eq!(staging_blobs_per_group(2, STAGING_BLOBS), 8);
    }
}
