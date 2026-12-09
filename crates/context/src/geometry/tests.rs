//! Tests of the cell-count geometry: at the trained cell count every value equals its frozen literal, the resident
//! window follows kv_plan, 512k scales linear sizes by exactly two, and invalid cell counts and boundaries.

use super::*;

#[test]
fn trained_geometry_reproduces_every_frozen_literal() {
    let g = QsaGeometry::TRAINED;
    assert_eq!(g.cells(), 262_144);
    assert_eq!(g.pages(), 65_536);
    assert_eq!(g.page_table_bytes(), 262_144);
    assert_eq!(g.pooled_rows(), 65_537); // qsa_prompt_index SIZES[0] = 65537 * 128 * 4
    assert_eq!(g.max_blocks(), 65_538); // qsa_prompt_index MAX_BLOCKS
    assert_eq!(g.host_payload_bytes(), Ok(276_824_064)); // QSA_PROMPT_MAX_SNAPSHOT_PAYLOAD_BYTES
    assert_eq!(g.mapped_host_bytes(), Ok(276_825_088)); // QSA_PROMPT_MAPPED_HOST_BYTES, host BYTES
    assert_eq!(g.stage_runs(), Ok([134_217_728, 134_217_728, 4_194_304, 4_194_304]));
    assert_eq!(g.stage_offsets(), Ok([0, 134_217_728, 268_435_456, 272_629_760]));
    assert_eq!(g.stage_bytes(), Ok(277_086_212)); // QSA_PROMPT_STAGE_BYTES
    assert_eq!(g.resident_bytes(0), Ok(34_865_152)); // QSA_PROMPT_RESIDENT_BYTES - MAP_BYTES
    assert_eq!(g.canonical_metadata_bytes(), Ok(65_536 * 160 + 4096));
    assert_eq!(g.index_image_bytes(), Ok((65_536 + 1) * 128 * 4 + 2048));
    assert_eq!(RESIDENT_RUNS.iter().sum::<usize>(), RESIDENT_RUNS_BYTES);
    assert_eq!(RESIDENT_RUNS[0], RESIDENT_PAGES * 2048);
    assert_eq!(RESIDENT_RUNS[2], RESIDENT_PAGES * 64);
    assert_eq!(g.rope_table_bytes(64), Ok(67_108_864));
}

#[test]
fn resident_window_follows_kv_plan_and_reproduces_the_frozen_pool_at_the_default() {
    let g = QsaGeometry::TRAINED;
    assert_eq!(g.resident_pages_for(KV_RESIDENT_DEFAULT_CELLS), Ok(RESIDENT_PAGES));
    assert_eq!(resident_runs(RESIDENT_PAGES), Ok(RESIDENT_RUNS));
    assert_eq!(stream_map_bytes(RESIDENT_PAGES), Ok(163_904));
    assert_eq!(g.resident_bytes_with(RESIDENT_PAGES, 163_904), g.resident_bytes(163_904));
    // max(resident, qsa_kv_resident_min()) rounded up to whole pages
    assert_eq!(g.resident_pages_for(1), Ok(5120));
    assert_eq!(g.resident_pages_for(20_480), Ok(5120));
    assert_eq!(g.resident_pages_for(20_481), Ok(5121));
    // 0: the whole context resident
    assert_eq!(g.resident_pages_for(0), Ok(65_536));
    assert_eq!(QsaGeometry::new(MAX_CELLS).unwrap().resident_pages_for(0), Ok(131_072));
    // a tiny context cannot be fully resident with fewer slots than the resolve block
    assert_eq!(QsaGeometry::new(1024).unwrap().resident_pages_for(0), Err(GeometryError::Resident(0)));
    assert_eq!(g.resident_pages_for(MAX_CELLS + 4), Err(GeometryError::Resident(MAX_CELLS + 4)));
    // production profile: 12 layers x (32768 cells x 1056 B) of VRAM KV
    assert_eq!(resident_runs(RESIDENT_PAGES).unwrap().iter().sum::<usize>(), 32_768 * KV_CELL_BYTES);
}

#[test]
fn production_profile_footprint() {
    // --max-context 262144 --kv int8 --kv-resident 32768 (the default here)
    let f = QsaGeometry::TRAINED.kv_stream_footprint(32_768, 12).unwrap();
    assert_eq!(f.resident_pages, 8192);
    assert_eq!(f.layer_vram_bytes, 34_603_008 + 262_144 + 163_904);
    assert_eq!(f.vram_bytes, 12 * 35_029_056);
    assert_eq!(f.pinned_host_bytes, 12 * 276_825_088);
    assert_eq!(f.stage_bytes, 277_086_212);
    // the smallest window frees 12 x 3072 pages x 4224 B of VRAM for expert slots
    let small = QsaGeometry::TRAINED.kv_stream_footprint(20_480, 12).unwrap();
    assert_eq!(f.vram_bytes - small.vram_bytes, 12 * 3072 * (4224 + 20));
    assert!(f.to_string().starts_with("kv int8 context=262144 resident=32768 cells (8192 pages/layer)"));
}

#[test]
fn the_footprint_scales_with_the_qsa_layers_of_the_model() {
    // Qwen4-35B has ten sparse attention layers: the same layer, ten of them
    let (flash, q4) = (12, 10);
    let on_flash = QsaGeometry::TRAINED.kv_stream_footprint(32_768, flash).unwrap();
    let on_q4 = QsaGeometry::TRAINED.kv_stream_footprint(32_768, q4).unwrap();
    assert_eq!(on_q4.layer_vram_bytes, on_flash.layer_vram_bytes);
    assert_eq!(on_q4.vram_bytes, 10 * 35_029_056);
    assert_eq!(on_q4.pinned_host_bytes, 10 * 276_825_088);
    assert_eq!(on_q4.stage_bytes, on_flash.stage_bytes);
}

#[test]
fn run_cell_bytes_are_the_original_kv_cell() {
    assert_eq!(RUN_CELL_BYTES.iter().sum::<usize>(), KV_CELL_BYTES);
    // PAGE bytes of the host image: a page of 4 cells
    assert_eq!(PAGE_CELLS * KV_CELL_BYTES, 4224);
}

#[test]
fn charter_512k_scales_every_cell_linear_size_by_exactly_two() {
    let a = QsaGeometry::TRAINED;
    let b = QsaGeometry::new(MAX_CELLS).unwrap();
    assert_eq!(b.pages(), 131_072);
    assert_eq!(b.page_table_bytes(), 524_288);
    assert_eq!(b.host_payload_bytes().unwrap(), 2 * a.host_payload_bytes().unwrap());
    assert_eq!(b.mapped_host_bytes(), Ok(553_649_152));
    assert_eq!(b.stage_runs(), Ok([268_435_456, 268_435_456, 8_388_608, 8_388_608]));
    assert_eq!(b.stage_offsets(), Ok([0, 268_435_456, 536_870_912, 545_259_520]));
    // staging pool: runs + table + status
    assert_eq!(b.stage_bytes(), Ok(2 * 276_824_064 + 524_288 + 4));
    // the resident runs do not grow, only the table does
    assert_eq!(b.resident_bytes(0), Ok(RESIDENT_RUNS_BYTES + 524_288));
    assert_eq!(b.rope_table_bytes(64), Ok(134_217_728));
    // 12 layers of mapped host memory (NativeQsaResources::mapped)
    assert_eq!(12 * b.mapped_host_bytes().unwrap(), 6_643_789_824);
}

#[test]
fn invalid_cell_counts_are_refused() {
    for n in [0, 1, 3, 262_145, MAX_CELLS + 4] {
        assert_eq!(QsaGeometry::new(n), Err(GeometryError::Cells(n)));
    }
    assert!(QsaGeometry::new(4).is_ok());
    assert!(QsaGeometry::new(393_216).is_ok());
}

#[test]
fn boundary_positions_against_the_cell_count() {
    for (cells, last, one_past) in [(262_144, 262_143, 262_144), (524_288, 524_287, 524_288)] {
        let g = QsaGeometry::new(cells).unwrap();
        assert!(g.admits_end(last + 1), "position {last} is the last cell");
        assert!(!g.admits_end(one_past + 1), "position {one_past} is out");
    }
}
