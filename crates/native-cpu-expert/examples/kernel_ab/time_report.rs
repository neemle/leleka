//! The KAB1-time JSON that `kernel_ab time` writes (writer "rust"), one section after the other.

#[allow(unused_imports)]
use super::*;

/// Everything the JSON says: what was prepared, what was measured, the pin at the end and the hash of the output.
pub(super) struct TimeReport<'a> {
    pub(super) p: &'a Prepared,
    pub(super) end: &'a PinEnd,
    pub(super) m: &'a Measured,
    pub(super) output_sha: &'a str,
}

/// The whole JSON text. The sections read the host (load average, current CPU, the clock) as they are built, in this
/// order.
pub(super) fn render_time_json(r: &TimeReport) -> String {
    let mut j = String::from(
        "{\n  \"format\": \"KAB1-time\",\n  \"version\": 1,\n  \"mode\": \"time\",\n  \"writer\": \"rust\",\n",
    );
    j += &section_command(r);
    j += &section_case(r);
    j += &section_tree(r);
    j += &section_pool(r);
    j += &section_pin(r);
    j += &section_buffers(r);
    j += &section_clock(r);
    j += &section_build();
    j += &section_result(r);
    j
}

/// The command line of the run, as `kab time` would print it.
fn time_command_line(r: &TimeReport) -> String {
    let t = &r.p.t;
    format!(
        "time --run-dir {} --case {} --slices {} --pin {} --out {}{}{}",
        t.dir.display(),
        t.case,
        t.slices,
        t.pin,
        t.out.display(),
        if r.p.has_slice_ms { format!(" --slice-ms {}", t.slice_ms) } else { String::new() },
        match t.regime {
            RegimeSel::Both => String::new(),
            RegimeSel::Resident => " --regime resident".to_owned(),
            RegimeSel::Streamed => " --regime streamed".to_owned(),
        }
    )
}

fn section_command(r: &TimeReport) -> String {
    format!(
        "  \"command_line\": {},\n  \"run_dir\": {},\n  \"manifest_sha256\": {},\n",
        jstr(&time_command_line(r)),
        jstr(&r.p.t.dir.display().to_string()),
        jstr(&r.p.tc.manifest_sha)
    )
}

fn section_case(r: &TimeReport) -> String {
    let header = r.p.tc.case.header;
    let (gu_name, down_name) =
        (gate_up_row(header.gu).map_or("?", |x| x.4), down_row(header.down).map_or("?", |x| x.4));
    format!(
        "  \"case\": {{\"id\": {}, \"gu_type\": {}, \"down_type\": {}, \"gu_name\": {}, \"down_name\": {}, \"rows\": \
        {}, \
         \"input_file\": {}, \"input_sha256\": {}, \"input_sha256_matches_manifest\": true, \"expert_bytes\": {}}},\n",
        jstr(&r.p.t.case),
        header.gu,
        header.down,
        jstr(gu_name),
        jstr(down_name),
        header.rows,
        jstr(&format!("case-{}.in", r.p.t.case)),
        jstr(&r.p.tc.in_sha256),
        r.p.plan.expert_bytes
    )
}

fn section_tree(r: &TimeReport) -> String {
    format!(
        "  \"tree\": {},\n  \"tree_detail\": {{\"tree\": {}, \"cpu_report\": [{}], \"strata_env\": {}}},\n  \
         \"effective_env\": {},\n",
        jstr(r.p.tree),
        jstr(r.p.tree),
        r.p.report.iter().map(|l| jstr(l)).collect::<Vec<_>>().join(", "),
        json_env(&r.p.env),
        json_env(&r.p.env)
    )
}

fn section_pool(r: &TimeReport) -> String {
    format!(
        "  \"pool\": {{\"workers\": 1, \"host_drains\": true, \"threads_observed\": [{}], \"note\": \
        \"DirectCpuPool::new(1): \
         one worker thread plus the calling thread that drains beside it (pool.cpp host_works_); both inherit the \
         one-CPU mask of the pin\"}},\n",
        r.end
            .threads
            .iter()
            .map(|(n, c)| format!(
                "{{\"name\": {}, \"cpu\": {}}}",
                jstr(n),
                c.map_or("null".to_owned(), |c| c.to_string())
            ))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// A busy fraction with four decimals, or `null` when it is unknown.
fn busy_json(f: Option<f64>) -> String {
    f.map_or("null".to_owned(), |v| jnum(v, 4))
}

fn section_pin(r: &TimeReport) -> String {
    let (s, e) = (&r.p.start, r.end);
    let sibling_busy = if s.sibling.is_some() { busy_json(busy_fraction(s.sib0, e.sib1)) } else { "null".to_owned() };
    format!(
        "  \"pin\": {{\"cpu\": {}, \"thread_siblings_list\": {}, \"sibling_cpu\": {}, \"physical_core_id\": {}, \
         \"pin_busy_fraction_during_run\": {}, \"sibling_busy_fraction_during_run\": {}, \"sibling_busy_note\": \
         \"/proc/stat jiffies of the sibling logical CPU between the start and the end of this process; it is \
         recorded, \
         no threshold is applied here\", \"scaling_governor\": {}, \"cpufreq_boost\": {}, \"loadavg_start\": {}, \
         \"loadavg_end\": {}, \"final_cpu\": {}}},\n",
        r.p.t.pin,
        jstr(&s.sib_text),
        s.sibling.map_or("null".to_owned(), |s| s.to_string()),
        jstr(&read_text(&format!("{}/topology/core_id", s.cpu_dir))),
        busy_json(busy_fraction(s.pin0, e.pin1)),
        sibling_busy,
        jstr(&read_text(&format!("{}/cpufreq/scaling_governor", s.cpu_dir))),
        jstr(&read_text("/sys/devices/system/cpu/cpufreq/boost")),
        jstr(&s.load0),
        jstr(&read_text("/proc/loadavg")),
        current_cpu().map_or("null".to_owned(), |c| c.to_string())
    )
}

fn section_buffers(r: &TimeReport) -> String {
    let stride = r.p.plan.stride;
    format!(
        "  \"buffers\": {{\"alignment_bytes\": {ALIGN}, \"expert_copy_stride_bytes\": {stride}, \
         \"activations_aligned\": true, \"scratch_aligned\": false, \"scratch_note\": \"the pool's own scratch is \
         allocated inside the crate\"}},\n"
    )
}

fn section_clock(r: &TimeReport) -> String {
    format!(
        "  \"clock_calibration\": {{\"method\": {}, \"source\": \"engine/strata/src/kernels/cpu/tq_cpu_parity.cpp \
        --bench: \
         core_ghz() lines 273-284, time_slice() lines 290-304; the dependent-add chain needs inline assembly, so the \
         safe Rust twin chains multiplies\", \"drop_rule\": {{\"source_file\": \
         \"engine/strata/src/kernels/cpu/tq_cpu_parity.cpp\", \"source_line\": 303, \"source_text\": \
         \"std::fabs(g1 - g0) > 0.05 * g0\", \"fraction\": {}, \"meaning\": \"a slice whose calibrated clock moved by \
         more than 5 percent between its before and after calibration is dropped\"}}, \"slice_ms_source\": \
         \"tq_cpu_parity.cpp:461 slice_ms = quick ? 40 : 60\", \"ghz_at_start\": {}, \"ghz_at_end\": {}, \
         \"tsc_invariant\": null, \"clocks\": \"monotonic ns (std::time::Instant); no TSC read: rdtsc and lfence are \
         unsafe intrinsics and the crate keeps unsafe_code = deny\"}},\n",
        jstr(CLOCK_METHOD),
        jnum(CLOCK_MOVED_FRACTION, 2),
        jnum(r.m.ghz0, 6),
        jnum(r.m.ghz1, 6)
    )
}

fn section_build() -> String {
    format!(
        "  \"build\": {{\"profile\": {}, \"rustflags\": {}, \"example\": \
        \"crates/native-cpu-expert/examples/kernel_ab.rs\"}},\n",
        jstr(if cfg!(debug_assertions) { "dev" } else { "release" }),
        jstr(&std::env::var("RUSTFLAGS").unwrap_or_default())
    )
}

/// The selfcheck, the final check, the output hash, the duration and the regimes.
fn section_result(r: &TimeReport) -> String {
    let (selfcheck, final_same) = (r.m.selfcheck, r.m.final_same);
    format!(
        "  \"selfcheck_bitwise_equal_first_call\": {selfcheck},\n  \"final_output_unchanged\": {final_same},\n  \
         \"output_sha256\": {},\n  \"duration_ns\": {},\n  \"timing_caveat\": \"numbers from a shared host are not \
         evidence by themselves; loadavg and the sibling busy fraction are recorded above\",\n  \"regimes\": [\n    \
         {}\n  ]\n}}\n",
        jstr(r.output_sha),
        mono_ns() - r.p.wall0,
        r.m.regimes.jsons.join(",\n    ")
    )
}
