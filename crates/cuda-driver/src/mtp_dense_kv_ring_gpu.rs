//! New bounded transport parity fixture; Root schedules sole GPU execution.
use super::*;
use crate::Driver;
fn cell(position: usize, value: bool) -> Vec<u8> {
    (0..512)
        .flat_map(|i| {
            let sign = if (position + i + usize::from(value)).is_multiple_of(3) {
                0x8000
            } else {
                0
            };
            let word: u16 =
                sign | 0x3000 | ((position * 17 + i * 11 + usize::from(value) * 7) % 1024) as u16;
            word.to_le_bytes()
        })
        .collect()
}
fn window(position: u32, value: bool) -> Vec<u8> {
    let width = (position as usize + 1).min(WINDOW);
    let first = position as usize + 1 - width;
    (first..first + width)
        .flat_map(|p| cell(p, value))
        .collect()
}
fn exact(
    context: &Context<'_>,
    ring: &mut MtpDenseKvRing<'_>,
    query: &DeviceBuffer<'_>,
    position: u32,
) {
    let kb = window(position, false);
    let vb = window(position, true);
    let mut k = context.allocate(kb.len()).unwrap();
    let mut v = context.allocate(vb.len()).unwrap();
    k.copy_from(&kb).unwrap();
    v.copy_from(&vb).unwrap();
    let mut old = context.allocate(6144 * 4).unwrap();
    let mut new = context.allocate(6144 * 4).unwrap();
    context
        .mtp_dense_attend_f16(query, &k, &v, &mut old, position)
        .unwrap();
    ring.attend(query, &mut new, position).unwrap();
    let mut a = vec![0; 6144 * 4];
    let mut b = vec![0; 6144 * 4];
    old.copy_to(&mut a).unwrap();
    new.copy_to(&mut b).unwrap();
    assert_eq!(a, b, "chronological ring differs at position {position}");
    assert!(
        a.as_chunks::<4>()
            .0
            .iter()
            .all(|w| f32::from_le_bytes(*w).is_finite())
    );
    for buffer in [k, v, old, new] {
        buffer.release().unwrap();
    }
}
#[test]
#[ignore = "Root-only explicitly scheduled new MTP KV transport parity; no model load"]
fn duplicated_ring_same_attention_reload_append_wrap() {
    assert_eq!(
        std::env::var("LELEKA_STRA169_RUN_MTP_KV_RING_PROOF").as_deref(),
        Ok("yes")
    );
    let driver = Driver::load().unwrap();
    let device = driver.device(0).unwrap();
    let refused = device.create_context(128 * 1024 * 1024 - 1).unwrap();
    assert!(matches!(
        refused.mtp_dense_kv_ring(),
        Err(Error::BudgetExceeded)
    ));
    assert_eq!(refused.allocated_bytes(), 0);
    refused.close().unwrap();
    let context = device.create_context(256 * 1024 * 1024).unwrap();
    let mut ring = context.mtp_dense_kv_ring().unwrap();
    assert_eq!(ring.allocated_bytes(), 128 * 1024 * 1024);
    let mut query = context.allocate(6144 * 4).unwrap();
    let q: Vec<u8> = (0..6144)
        .flat_map(|i| (((i % 23) as f32 - 11.0) / 32.0).to_le_bytes())
        .collect();
    query.copy_from(&q).unwrap();
    for start in [0, 62, 63, 32766, 32767, 65535, 170000, 190000, 262142] {
        ring.reload(start, &window(start, false), &window(start, true))
            .unwrap();
        exact(&context, &mut ring, &query, start);
        if start == 190000 {
            // A valid immediate successor and exact row extents reach the
            // driver's finite check before any transfer or state mutation.
            let before = context.allocated_bytes();
            let mut bad = cell(start as usize + 1, false);
            bad[..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
            assert!(matches!(
                ring.append(start + 1, &bad, &cell(start as usize + 1, true)),
                Err(Error::InvalidQwenShape)
            ));
            assert_eq!(before, context.allocated_bytes());
            exact(&context, &mut ring, &query, start);
        }
        ring.append(
            start + 1,
            &cell(start as usize + 1, false),
            &cell(start as usize + 1, true),
        )
        .unwrap();
        exact(&context, &mut ring, &query, start + 1);
        // Same numerical span may be read repeatedly without another publication.
        exact(&context, &mut ring, &query, start + 1);
        assert!(
            ring.append(
                start + 1,
                &cell(start as usize + 1, false),
                &cell(start as usize + 1, true)
            )
            .is_err()
        );
    }
    let before = context.allocated_bytes();
    assert!(ring.reload(crate::MAX_CONTEXT_CELLS as u32, &[], &[]).is_err());
    // Mature-window reload must reject short extents independently.
    assert!(
        ring.reload(262143, &cell(262143, false), &cell(262143, true))
            .is_err()
    );
    assert_eq!(before, context.allocated_bytes());
    query.release().unwrap();
    ring.close().unwrap();
    assert_eq!(context.allocated_bytes(), 0);
    context.close().unwrap();
}
