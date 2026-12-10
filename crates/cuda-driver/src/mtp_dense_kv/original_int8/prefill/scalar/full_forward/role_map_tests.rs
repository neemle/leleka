//! Tests of full_forward.rs.
use super::*;

/// (buffer index, byte offset in the arena, size)
type Span = (usize, usize, usize);

/// The scalar (prefix) buffers as arena spans; each must fit its physical role.
fn scalar_spans(arena: &physical_layout::Layout, t: usize) -> Vec<Span> {
    let view = arena.scalar();
    let sizes = Scratch::new(t, &arena.shape).expect("scalar layout").sizes;
    let mut scalar: Vec<Span> = Vec::new();
    for (index, size) in sizes.iter().copied().enumerate() {
        assert!(size <= arena_role_size(arena, view.offsets[index]), "scalar {index}");
        scalar.push((index, view.offsets[index], size));
    }
    scalar
}
/// The tail buffers that have a physical role, as arena spans.
fn tail_spans(arena: &physical_layout::Layout, tail: &TailLayout) -> Vec<Span> {
    let mut tails: Vec<Span> = Vec::new();
    for (index, size) in tail.sizes.iter().copied().enumerate() {
        if let Some((role, offset)) = physical_layout::Layout::full_role(index) {
            tails.push((index, arena.offsets[role] + offset, size));
        }
    }
    tails
}
/// The scalar spans are disjoint, and overlap a tail span only where Original shares the record.
fn assert_only_records_shared(t: usize, scalar: &[Span], tails: &[Span]) {
    for (i, a) in scalar.iter().enumerate() {
        for b in &scalar[..i] {
            assert!(a.1 + a.2 <= b.1 || b.1 + b.2 <= a.1, "scalar {} and {} overlap", a.0, b.0);
        }
        for b in tails {
            let overlap = a.1 < b.1 + b.2 && b.1 < a.1 + a.2;
            let intended = matches!((a.0, b.0), (13, 31) | (14, 32));
            assert!(!overlap || intended, "T={t}: scalar {} overlaps tail {}", a.0, b.0);
        }
    }
}
/// (buffer index, role, offset in the role, size)
type RoleSpan = (usize, usize, usize, usize);

/// Every tail buffer that has a physical role fits it.
fn role_spans(arena: &physical_layout::Layout, tail: &TailLayout, t: usize) -> Vec<RoleSpan> {
    let mut spans: Vec<RoleSpan> = Vec::new();
    for (index, size) in tail.sizes.iter().copied().enumerate() {
        let Some((role, offset)) = physical_layout::Layout::full_role(index) else {
            continue;
        };
        assert!(
            offset + size <= arena.sizes[role],
            "T={t} tail {index} needs {size} at {offset} of role {role} ({})",
            arena.sizes[role]
        );
        spans.push((index, role, offset, size));
    }
    spans
}
/// No two spans of one role overlap.
fn assert_roles_disjoint(t: usize, spans: &[RoleSpan]) {
    for (i, a) in spans.iter().enumerate() {
        for b in &spans[..i] {
            assert!(
                a.1 != b.1 || a.2 + a.3 <= b.2 || b.2 + b.3 <= a.2,
                "T={t} tail {} and {} overlap in role {}",
                a.0,
                b.0,
                a.1
            );
        }
    }
}

/// `handle()` places every legacy TailLayout buffer at a literal MtpDrafter
/// role of the shared physical arena (`Layout::full_role`). Each mapped span
/// must fit its role and no two may overlap; a permuted table (hit_dst / parts
/// / hit_slot once pointed at roles 34..36) makes `handle` fail for every draft.
/// The scalar (prefix) view and the tail view address one arena. The only
/// legitimate sharing is Original's own: `step_` and `pos_` (scalar 13/14 =
/// tail 31/32). Anything else overlapping (it once happened to the two
/// injection buffers) is a data race between the two halves of a round.
#[test]
fn scalar_and_tail_views_share_only_step_and_position_records() {
    for shape in SHAPES {
        for t in 1..=8 {
            let tail = TailLayout::new(&shape, 248_320, t, true).expect("tail layout");
            let arena = physical_layout::Layout::new(t, shape).expect("physical layout");
            let scalar = scalar_spans(&arena, t);
            let tails = tail_spans(&arena, &tail);
            assert_only_records_shared(t, &scalar, &tails);
        }
    }
}

/// The draft shapes the host serves: Flash-Next (the literals it was written with) and Qwen4.
const SHAPES: [DraftShape; 2] = [DraftShape::FLASH_NEXT, DraftShape::QWEN4_35B];

/// The first 28 tail roles of Flash-Next, as the upstream carve wrote them out.
const FLASH_NEXT_TAIL: [usize; 28] = [
    49152,
    24576,
    24576,
    24576,
    10240,
    2048,
    40,
    40,
    40,
    102400,
    40,
    10240,
    80,
    44,
    16,
    2720,
    320,
    10 * 1280 * 4 + 6800 + 2 * 800 + 320,
    2560,
    2560,
    16,
    1280,
    4,
    5120,
    10240,
    40960,
    640,
    TAIL_FLAGS * 4,
];

/// The Flash-Next tail sizes are the literals of the upstream carve, byte for byte.
#[test]
fn flash_next_tail_sizes_keep_their_literals() {
    let tail = TailLayout::new(&DraftShape::FLASH_NEXT, 248_320, 1, false).expect("tail layout");
    assert_eq!(tail.sizes[..28], FLASH_NEXT_TAIL);
}

/// The Qwen4 tail is planned from its own widths: every buffer fits its role of the Qwen4 arena.
#[test]
fn qwen4_tail_sizes_follow_the_profile() {
    let shape = DraftShape::QWEN4_35B;
    let tail = TailLayout::new(&shape, 248_320, 1, false).expect("tail layout");
    assert_eq!(tail.sizes[0], 4 * shape.query_rows());
    assert_eq!(tail.sizes[1], 4 * shape.attention_width());
    assert_eq!(tail.sizes[5], 4 * 256);
    assert_eq!(tail.sizes[6], 4 * 8);
    assert_eq!(tail.sizes[9], 4 * 8 * 2048);
    assert_eq!(tail.sizes[18], 4 * 512);
    assert_eq!(tail.sizes[25], 4 * shape.hc_width());
}

/// The retained-weight extents of the Flash-Next shape are the literals the owners were checked against.
#[test]
fn flash_next_full_extents_keep_their_literals() {
    let literal: [usize; 15] = [
        12288 * 80 * 34,
        1024,
        2560 * 192 * 34,
        40960,
        320 * 10240 * 2,
        10240 * 320 * 2,
        4 * 10240 * 2,
        512 * 2560 * 2,
        640 * 80 * 34,
        640 * 80 * 34,
        2560 * 20 * 34,
        5120,
        40960,
        320 * 10240 * 2,
        10240 * 320 * 2,
    ];
    assert_eq!(full_extents(&DraftShape::FLASH_NEXT), literal);
}

/// The ten prefix roles and the injection matrix of the Flash-Next shape, as they were written out.
#[test]
fn flash_next_prefix_extents_keep_their_literals() {
    let prefix: [usize; 11] = [
        10240,
        2560 * 80 * 34,
        40960,
        2560 * 80 * 34,
        40960,
        320 * 10240 * 2,
        10240 * 320 * 2,
        512 * 80 * 34,
        512 * 80 * 34,
        1024,
        4 * 10240 * 2,
    ];
    assert_eq!(role_extents(&DraftShape::FLASH_NEXT), prefix);
}

/// The Qwen4 extents are what the converted pack holds: the nine Q8_0 projections and the BF16 matrices.
#[test]
fn qwen4_full_extents_match_the_pack_tensors() {
    let shape = DraftShape::QWEN4_35B;
    let extents = full_extents(&shape);
    assert_eq!(extents[0], 8192 * 64 * 34);
    assert_eq!(extents[7], 256 * 2048 * 2);
    assert_eq!(extents[10], 2048 * 16 * 34);
    let prefix = role_extents(&shape);
    assert_eq!(prefix[1], 2048 * 64 * 34);
    assert_eq!(prefix[7], 512 * 64 * 34);
    assert_eq!(prefix[10], 8 * 8192);
}

fn arena_role_size(arena: &physical_layout::Layout, offset: usize) -> usize {
    let role = arena.offsets.iter().position(|o| *o == offset).expect("role start");
    arena.sizes[role]
}

#[test]
fn tail_buffers_fit_their_physical_roles_without_overlap() {
    for shape in SHAPES {
        for t in 1..=8 {
            for coupled in [false, true] {
                let tail = TailLayout::new(&shape, 248_320, t, coupled).expect("tail layout");
                let arena = physical_layout::Layout::new(t, shape).expect("physical layout");
                let spans = role_spans(&arena, &tail, t);
                assert_roles_disjoint(t, &spans);
            }
        }
    }
}
