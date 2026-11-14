//! Tests of tests by topic (moved out of the test file by STRA-338):
//! flash_and_poison_signatures_match_their_cuda_source, s_gemv_signatures_match_their_cuda_source,
//! index_constants_and_planners_point_at_the_named_entries, every_planned_launch_conforms_to_its_entry ....

use super::{
    FLASH_ENTRIES, FLASH_SHORT, Kernel, MAX_ENTRY_ARGUMENTS, POISON_ENTRIES, POISON_F32, Plan, Program, Role,
    S_GEMV_ENTRIES, SForm, Slot, arg_kinds, conforms, flash, flash_bytes, flash_slots, kinds_in, macro_kinds,
    poison_slots, s_gemv_entry_index, s_gemv_slots, s_operand_bytes, sg,
};

#[test]
fn flash_and_poison_signatures_match_their_cuda_source() {
    for program in [Program::NativeFlashAttn, Program::DevicePoison] {
        for entry in program.entries() {
            let name = entry.name.to_str().unwrap();
            assert_eq!(kinds_in(program.source(), name), arg_kinds(entry), "{name}");
            assert!(entry.args.len() <= MAX_ENTRY_ARGUMENTS);
        }
    }
    assert!(Program::NativeFlashAttn.source().contains("__launch_bounds__(128, 1)"));
    assert_eq!(flash::LAUNCH.block[0] * flash::LAUNCH.block[1], 128);
}

#[test]
fn s_gemv_signatures_match_their_cuda_source() {
    let source = Program::SGemvLegacy.source();
    let fp16 = macro_kinds(source, "LELEKA_S_FP16_ARGS");
    let q8 = macro_kinds(source, "LELEKA_S_Q8_ARGS");
    assert_eq!(fp16, ["ptr", "ptr", "ptr", "ptr", "ptr", "i64", "i64", "i32", "i32", "i32", "i32"]);
    assert_eq!(q8, fp16);
    for (index, entry) in S_GEMV_ENTRIES.iter().enumerate() {
        let name = entry.name.to_str().unwrap();
        assert_eq!(name, Kernel::ALL_ENTRIES[index]);
        let want = arg_kinds(entry);
        let got: Vec<&str> = if name.starts_with("leleka_s_gemv_split_") {
            // spelled out in LELEKA_S_GEMV_SPLIT: the fp16 form plus group_shift and threads_per_row
            let mut k = fp16.clone();
            k.splice(10..10, ["i32"]);
            k.push("i32");
            k
        } else if name.starts_with("leleka_s_gemv_q8") && name.contains("split") {
            q8.clone()
        } else if name.starts_with("leleka_s_gemv_") {
            fp16.clone()
        } else {
            kinds_in(source, name)
        };
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn index_constants_and_planners_point_at_the_named_entries() {
    let name = |p: Program, i: usize| p.entries()[i].name.to_str().unwrap();
    assert_eq!(name(Program::NativeFlashAttn, FLASH_SHORT), flash::ENTRY);
    assert_eq!(name(Program::DevicePoison, POISON_F32), crate::device_arena::ENTRY_POISON);
    let form = SForm { code_bits: 4, code_bias: -8, group_elems: 32, ..SForm::default() };
    let plan = sg::plan_s_gemv_split(512, 8, &form, 64, false).unwrap().unwrap();
    assert_eq!(name(Program::SGemvLegacy, s_gemv_entry_index(plan.kernel)), "leleka_s_gemv_split_4");
    for (i, e) in Kernel::ALL_ENTRIES.iter().enumerate() {
        assert_eq!(S_GEMV_ENTRIES[i].name.to_str().unwrap(), *e);
    }
}

fn planned_s_gemv_kernels(form: &SForm, offset: bool) -> Vec<Plan> {
    let (n_in, n_out) = (1024, 6);
    let mut plans: Vec<Plan> = Vec::new();
    plans.extend(sg::plan_s_gemv(n_in, n_out, form, offset).ok().flatten());
    plans.extend(sg::plan_s_gemv_split(n_in, n_out, form, 64, offset).ok().flatten());
    plans.extend(sg::plan_s_gemv_q8k(n_in, n_out, form).ok().flatten());
    plans.extend(sg::plan_s_gemv_q8k_split(n_in, n_out, form).ok().flatten());
    plans.extend(sg::plan_s_gemv_q8_0_split(n_in, n_out, form).ok().flatten());
    plans
}

fn assert_plan_conforms_with_operand_sizes(plan: &Plan, form: &SForm, offset: bool) {
    let (n_in, n_out) = (1024, 6);
    let entry = &S_GEMV_ENTRIES[s_gemv_entry_index(plan.kernel)];
    let slots = s_gemv_slots(plan, form, n_in, n_out, offset);
    assert!(conforms(entry, &slots), "{:?}", plan.kernel);
    let bytes = s_operand_bytes(plan.kernel, form, n_in, n_out).unwrap();
    assert_eq!(bytes.offset.is_some(), form.has_offset);
    assert_eq!(bytes.y, 24);
}

fn count_conforming_s_gemv_plans(form: &SForm) -> usize {
    let mut planned = 0;
    for offset in [false, true] {
        if form.has_offset && !offset {
            continue;
        }
        for plan in planned_s_gemv_kernels(form, offset) {
            assert_plan_conforms_with_operand_sizes(&plan, form, offset);
            planned += 1;
        }
    }
    planned
}

fn count_conforming_s2_gemv_plans() -> usize {
    let plans = [
        sg::plan_s2_gemv(1024, 6).unwrap().unwrap(),
        sg::plan_s2_gemv_quads(1024, 6, 64).unwrap().unwrap(),
        sg::plan_s2_gemv_q8(1024, 6, 64).unwrap().unwrap(),
        sg::plan_s2_gemv_fast(1024, 6, 64, true).unwrap().unwrap(),
        sg::plan_s2_gemv_fast(1024, 6, 64, false).unwrap().unwrap(),
    ];
    let mut planned = 0;
    for plan in plans {
        let entry = &S_GEMV_ENTRIES[s_gemv_entry_index(plan.kernel)];
        let slots = s_gemv_slots(&plan, &SForm::default(), 1024, 6, false);
        assert!(conforms(entry, &slots), "{:?}", plan.kernel);
        planned += 1;
    }
    planned
}

#[test]
fn every_planned_launch_conforms_to_its_entry() {
    let forms = [
        SForm { code_bits: 2, code_bias: -1, group_elems: 64, ..SForm::default() },
        SForm { code_bits: 4, code_bias: -8, group_elems: 32, has_offset: true, ..SForm::default() },
        SForm { code_bits: 8, code_bias: -128, group_elems: 64, codebook: sg::Codebook::Iq4Nl, ..SForm::default() },
    ];
    let mut planned = 0;
    for form in forms {
        planned += count_conforming_s_gemv_plans(&form);
    }
    planned += count_conforming_s2_gemv_plans();
    assert!(planned >= 20, "{planned}");
}

fn oracle_split_form() -> SForm {
    SForm {
        code_bits: 4,
        code_bias: -8,
        group_elems: 32,
        codebook: sg::Codebook::Iq4Nl,
        has_offset: true,
        ..SForm::default()
    }
}

fn assert_split_slots_follow_the_oracle(form: &SForm) {
    let plan = sg::plan_s_gemv_split(512, 8, form, 64, true).unwrap().unwrap();
    let slots = s_gemv_slots(&plan, form, 512, 8, true);
    assert_eq!(
        slots,
        vec![
            Slot::Ptr(Role::X),
            Slot::Ptr(Role::Codes),
            Slot::Ptr(Role::Scales),
            Slot::Ptr(Role::Offset),
            Slot::Ptr(Role::Y),
            Slot::I64(512),
            Slot::I64(8),
            Slot::I32(-8),
            Slot::I32(1),
            Slot::I32(32),
            Slot::I32(5),
            Slot::I32(1),
            Slot::I32(64),
        ]
    );
    assert_eq!((plan.launch.grid, plan.launch.block, plan.launch.dynamic_shared), ([8, 1, 1], [64, 1, 1], 256));
}

fn assert_q8_split_slots_take_the_shift(form: &SForm) {
    // the Q8 split kernels take the shift in place of the group
    let plan = sg::plan_s_gemv_q8k_split(512, 8, form).unwrap().unwrap();
    let slots = s_gemv_slots(&plan, form, 512, 8, true);
    assert_eq!(&slots[7..], &[Slot::I32(-8), Slot::I32(1), Slot::I32(5), Slot::I32(1)]);
}

fn assert_a_form_without_offset_passes_null(form: &SForm) {
    // a form without an offset passes a null offset pointer
    let none = SForm { has_offset: false, ..*form };
    let plan = sg::plan_s_gemv(512, 8, &none, false).unwrap().unwrap();
    assert_eq!(s_gemv_slots(&plan, &none, 512, 8, false)[3], Slot::Null);
}

#[test]
fn slot_values_follow_the_oracle_driver() {
    // oracle/drivers/s_gemv_legacy.cpp: split passes (bias, codebook, group, shift_of(group), has_offset, tpr)
    let form = oracle_split_form();
    assert_split_slots_follow_the_oracle(&form);
    assert_q8_split_slots_take_the_shift(&form);
    assert_a_form_without_offset_passes_null(&form);
}

#[test]
fn operand_sizes_follow_the_pack_format() {
    let form = SForm { code_bits: 4, code_bias: -8, group_elems: 32, has_offset: true, ..SForm::default() };
    let b = s_operand_bytes(Kernel::SGemvSplit(4), &form, 512, 8).unwrap();
    assert_eq!((b.x, b.codes, b.scales, b.offset, b.y), (1024, 8 * 256, 8 * 16 * 4, Some(8 * 16 * 4), 32));
    let b = s_operand_bytes(Kernel::SGemvQ8k(4), &form, 512, 8).unwrap();
    assert_eq!(b.x, 2 * 292);
    let b = s_operand_bytes(Kernel::SGemvQ80Split(4), &form, 512, 8).unwrap();
    assert_eq!(b.x, 16 * 34);
    let b = s_operand_bytes(Kernel::S2GemvQ8, &SForm::default(), 512, 8).unwrap();
    assert_eq!((b.x, b.codes, b.scales, b.offset), (16 * 34, 8 * 128, 8 * 8 * 4, None));
    assert!(s_operand_bytes(Kernel::SGemv(2), &SForm::default(), 0, 8).is_err());
    assert!(s_operand_bytes(Kernel::SGemv(2), &SForm { group_elems: 64, ..SForm::default() }, 100, 8).is_err());
}

#[test]
fn flash_and_poison_slots_and_sizes() {
    let slots = flash_slots(256, true);
    assert!(conforms(&FLASH_ENTRIES[0], &slots));
    assert_eq!(slots[4..7], [Slot::I32(256), Slot::I32(256), Slot::F32(0.0625)]);
    assert_eq!(flash_slots(256, false)[9], Slot::Null);
    assert!(conforms(&FLASH_ENTRIES[0], &flash_slots(7, false)));
    let b = flash_bytes(4096).unwrap();
    assert_eq!((b.q, b.kv, b.step, b.out, b.status, b.mask), (24576, 4096 * 1024, 16, 24576, 4, 512));
    assert!(flash_bytes(255).is_err());
    let slots = poison_slots(1000).unwrap();
    assert_eq!(slots, vec![Slot::Ptr(Role::Poison), Slot::I64(1000)]);
    assert!(conforms(&POISON_ENTRIES[0], &slots));
    assert!(poison_slots(u64::MAX).is_err());
    // a mismatching scalar kind never conforms
    assert!(!conforms(&POISON_ENTRIES[0], &[Slot::Ptr(Role::Poison), Slot::I32(1)]));
    assert!(!conforms(&POISON_ENTRIES[0], &[Slot::Ptr(Role::Poison)]));
}
