//! Builds the ordered kernel-argument slots of a planned S-form GEMV (pointers, sizes, code bias, codebook, shift),
//! one layout per kernel variant; kept apart so program.rs holds only the catalogue and its admission.

use super::{Kernel, Plan, Role, SForm, Slot};

/// The kernel arguments of a planned S-form GEMV, in the entry's order. `offset_present` is `offset != nullptr`.
pub fn s_gemv_slots(plan: &Plan, form: &SForm, n_in: i64, n_out: i64, offset_present: bool) -> Vec<Slot> {
    let offset = if offset_present { Slot::Ptr(Role::Offset) } else { Slot::Null };
    let tpr = Slot::I32(plan.launch.block[0] as i32);
    let slots = |with_offset: bool, tail: &[Slot]| head_slots(offset, n_in, n_out, with_offset, tail);
    let (bias, codebook, has_offset) =
        (Slot::I32(form.code_bias), Slot::I32(form.codebook as i32), Slot::I32(i32::from(form.has_offset)));
    let (group, shift) = (Slot::I32(form.group_elems), Slot::I32(plan.group_shift));
    match plan.kernel {
        Kernel::SGemv(_) | Kernel::SGemvQ8k(_) => slots(true, &[bias, codebook, group, has_offset]),
        Kernel::SGemvSplit(_) => slots(true, &[bias, codebook, group, shift, has_offset, tpr]),
        Kernel::SGemvQ8kSplit(_) | Kernel::SGemvQ80Split(_) => slots(true, &[bias, codebook, shift, has_offset]),
        Kernel::S2Gemv => slots(false, &[]),
        Kernel::S2GemvQuads | Kernel::S2GemvQ8 | Kernel::S2GemvFastStaged | Kernel::S2GemvFastUnstaged => {
            slots(false, &[tpr])
        }
    }
}

/// `x, codes, scales, [offset,] y, n_in, n_out`, then the kernel-specific `tail`.
fn head_slots(offset: Slot, n_in: i64, n_out: i64, with_offset: bool, tail: &[Slot]) -> Vec<Slot> {
    let mut v = vec![Slot::Ptr(Role::X), Slot::Ptr(Role::Codes), Slot::Ptr(Role::Scales)];
    if with_offset {
        v.push(offset);
    }
    v.push(Slot::Ptr(Role::Y));
    v.extend([Slot::I64(n_in), Slot::I64(n_out)]);
    v.extend(tail.iter().copied());
    v
}
