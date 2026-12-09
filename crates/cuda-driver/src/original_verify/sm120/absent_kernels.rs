//! A kernel set states which hand-specialised kernels it lacks; their switches stay off.

use super::Sm120Switches;
use leleka_model_profile::SpecialisedKernel;

impl Sm120Switches {
    /// These switches with the kernels a set lacks turned off, whatever asked for them.
    pub fn without(mut self, absent: &[SpecialisedKernel]) -> Self {
        for kernel in absent {
            match kernel {
                SpecialisedKernel::AttnDaily => self.attn_daily = false,
                SpecialisedKernel::GuSwiglu => self.gu_swiglu = false,
                SpecialisedKernel::DownSub16 => self.down_sub16 = false,
                SpecialisedKernel::GdnFused => self.fused_gdn = false,
                SpecialisedKernel::GrDownFused => self.gr_down_fused = false,
                SpecialisedKernel::GdnPrefillTensorCore => {}
            }
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_set_without_a_specialised_kernel_keeps_its_switch_off() {
        let all = Sm120Switches::resolve(12, 0, |_| Some("1".to_owned()));
        assert!(all.attn_daily && all.gu_swiglu && all.down_sub16);
        let q4 = all.without(leleka_model_profile::QWEN4_35B.absent);
        assert!(!(q4.attn_daily || q4.gu_swiglu || q4.down_sub16 || q4.fused_gdn || q4.gr_down_fused));
        assert!(q4.combine_vec4);
    }
}
