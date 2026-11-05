//! Moved out of the parent module by STRA-338: fn s_gemv_slots.

#[allow(unused_imports)]
use super::*;


/// The kernel arguments of a planned S-form GEMV, in the entry's order. `offset_present` is `offset != nullptr`.
pub fn s_gemv_slots(
    plan: &Plan,
    form: &SForm,
    n_in: i64,
    n_out: i64,
    offset_present: bool,
) -> Vec<Slot> {
    let offset = if offset_present {
        Slot::Ptr(Role::Offset)
    } else {
        Slot::Null
    };
    let tpr = Slot::I32(plan.launch.block[0] as i32);
    let head = |with_offset: bool| -> Vec<Slot> {
        let mut v = vec![
            Slot::Ptr(Role::X),
            Slot::Ptr(Role::Codes),
            Slot::Ptr(Role::Scales),
        ];
        if with_offset {
            v.push(offset);
        }
        v.push(Slot::Ptr(Role::Y));
        v.extend([Slot::I64(n_in), Slot::I64(n_out)]);
        v
    };
    let (bias, codebook, has_offset) = (
        Slot::I32(form.code_bias),
        Slot::I32(form.codebook as i32),
        Slot::I32(i32::from(form.has_offset)),
    );
    match plan.kernel {
        Kernel::SGemv(_) | Kernel::SGemvQ8k(_) => {
            let mut v = head(true);
            v.extend([bias, codebook, Slot::I32(form.group_elems), has_offset]);
            v
        }
        Kernel::SGemvSplit(_) => {
            let mut v = head(true);
            v.extend([
                bias,
                codebook,
                Slot::I32(form.group_elems),
                Slot::I32(plan.group_shift),
                has_offset,
                tpr,
            ]);
            v
        }
        Kernel::SGemvQ8kSplit(_) | Kernel::SGemvQ80Split(_) => {
            let mut v = head(true);
            v.extend([bias, codebook, Slot::I32(plan.group_shift), has_offset]);
            v
        }
        Kernel::S2Gemv => head(false),
        Kernel::S2GemvQuads
        | Kernel::S2GemvQ8
        | Kernel::S2GemvFastStaged
        | Kernel::S2GemvFastUnstaged => {
            let mut v = head(false);
            v.push(tpr);
            v
        }
    }
}
