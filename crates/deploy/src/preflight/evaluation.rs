//! The preflight run: every check in order, over the host facts, the profile and what the plan needs.

use super::{
    Check, Facts, Needs, Profile, Report, cuda_libraries, disk, download_hints, gpu, kar_source, memory, platform,
    resource_preset, service_host, wsl_filesystem,
};

pub fn evaluate(facts: &Facts, profile: &Profile, needs: &Needs) -> Report {
    let mut checks = Vec::new();
    // Nothing else can be judged on another OS.
    if platform::check_platform(facts, &mut checks) {
        run_checks(facts, profile, needs, &mut checks);
    }
    Report {
        profile: profile.name.clone(),
        checks,
    }
}

fn run_checks(facts: &Facts, profile: &Profile, needs: &Needs, checks: &mut Vec<Check>) {
    gpu::check_gpu(facts, profile, needs, checks);
    resource_preset::check_resource_preset(needs, checks);
    memory::check_ram(facts, profile, needs, checks);
    kar_source::check_kar_source(facts, profile, checks);
    cuda_libraries::check_cublas(facts, needs, checks);
    cuda_libraries::check_libcuda(facts, checks);
    wsl_filesystem::check_wsl_filesystem(facts, checks);
    disk::check_disk(facts, needs, checks);
    service_host::check_systemd(facts, needs, checks);
    service_host::check_ports(facts, needs, checks);
    service_host::check_api_bind(needs, checks);
    service_host::check_binaries(facts, needs, checks);
    download_hints::check_hf_token(facts, needs, checks);
    download_hints::check_expert_tier(profile, needs, checks);
}
