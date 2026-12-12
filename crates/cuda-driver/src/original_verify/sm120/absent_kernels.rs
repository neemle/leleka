//! A kernel set states which hand-specialised kernels it lacks; their switches stay off, and a switch that was asked
//! for is refused by name (`refusals`), never left to fail inside a recording.

use super::Sm120Switches;
use leleka_model_profile::{KernelSet, SpecialisedKernel};

impl Sm120Switches {
    /// These switches with the kernels a set lacks turned off, whatever asked for them.
    pub fn without(mut self, absent: &[SpecialisedKernel]) -> Self {
        for kernel in absent {
            for (_, switch) in self.switches_of(*kernel) {
                *switch = false;
            }
        }
        self
    }

    /// The switches of these that `set` lacks the kernel for, each with the line that refuses it.
    pub fn refusals(mut self, set: &KernelSet) -> Vec<String> {
        let mut lines = Vec::new();
        for kernel in set.absent {
            for (variable, switch) in self.switches_of(*kernel) {
                if *switch {
                    let (id, why) = (set.id, kernel.written_for());
                    lines.push(format!(
                        "{variable} refused: the {id} kernel set has no {kernel:?} kernel (written for {why}); \
                         the switch stays off"
                    ));
                }
            }
        }
        lines
    }

    /// The switches (and their variables) that need `kernel`.
    fn switches_of(&mut self, kernel: SpecialisedKernel) -> Vec<(&'static str, &mut bool)> {
        match kernel {
            SpecialisedKernel::AttnDaily => vec![("LELEKA_SM120_ATTN_DAILY", &mut self.attn_daily)],
            SpecialisedKernel::GuSwiglu => vec![("LELEKA_SM120_GU_SWIGLU", &mut self.gu_swiglu)],
            SpecialisedKernel::DownSub16 => vec![("LELEKA_SM120_DOWN_SUB16", &mut self.down_sub16)],
            SpecialisedKernel::GdnFused => vec![
                ("LELEKA_SM120_FUSED_GDN", &mut self.fused_gdn),
                ("LELEKA_SM120_GDN_AB_UNROLL", &mut self.gdn_ab_unroll),
            ],
            SpecialisedKernel::GrDownFused => vec![("LELEKA_SM120_GR_DOWN_FUSED", &mut self.gr_down_fused)],
            SpecialisedKernel::GdnPrefillTensorCore => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_set_without_a_specialised_kernel_keeps_its_switch_off() {
        let all = Sm120Switches::resolve(12, 0, |_| Some("1".to_owned()));
        assert!(all.attn_daily && all.gu_swiglu && all.down_sub16 && all.gdn_ab_unroll);
        let q4 = all.without(leleka_model_profile::QWEN4_35B.absent);
        assert!(!(q4.attn_daily || q4.gu_swiglu || q4.down_sub16 || q4.fused_gdn || q4.gdn_ab_unroll));
        // the q4_lite set has its own image of the fused hc split + down kernel (ptx-q4lite, 2048 wide)
        assert!(q4.gr_down_fused && q4.combine_vec4);
    }

    #[test]
    fn a_requested_switch_the_set_lacks_is_refused_by_name_and_an_unrequested_one_is_not() {
        let q4 = &leleka_model_profile::QWEN4_35B;
        let asked = Sm120Switches::resolve(12, 0, |k| (k == "LELEKA_SM120_GDN_AB_UNROLL").then(|| "1".to_owned()));
        let lines = asked.refusals(q4);
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(lines[0].starts_with("LELEKA_SM120_GDN_AB_UNROLL refused: the qwen4-35b kernel set has no GdnFused"));
        assert!(Sm120Switches::resolve(12, 0, |_| None).refusals(q4).is_empty());
        assert!(asked.refusals(&leleka_model_profile::FLASH_NEXT).is_empty());
    }
}
