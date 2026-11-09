// Included by microbench.cu inside namespace strata::kernels::microbench: the byte-level comparison of the outputs, per window rows T.
//
//   A. upstream down kernel alone, masks 0 / 5 / 133: `part` and `ssg` (its own output buffers) byte for byte against mask 0
//      (upstream claims bitwise: gr_v3_screen), then through mb_finalize_down the quantities ours writes: lo, inject_out, rs.
//   B. ours down alone (chain_gr_split + chain_gr_down_t2w8_nb4): sealed PTX against the nvcc cubin byte for byte (lo, inject_out, rs).
//   C. ours (sealed PTX) against each upstream mask: lo, inject_out, rs (the down stage's result), as bit differences, largest absolute /
//      relative difference and largest distance in units in the last place.
//   D. the whole read (ours split+down+up8, upstream fused_gr_read_multi = gr_down_v3 + gr_up_v3): R (updated in place), rs, inject_out, mixed.
// Ours and upstream do NOT sum the 10240 products of a dot in the same order (ours: the activations normalised by the split kernel, tiles in
// order, one warp row; upstream: per stream on unnormalised values, scaled afterwards), so bitwise equality is not expected: the numbers are the answer.
struct Diff { size_t n = 0, bits = 0, nonfinite_a = 0, nonfinite_b = 0; double max_abs = 0, max_rel = 0; long long max_ulp = 0; };
static long long ordered_bits(float x) { int32_t i; std::memcpy(&i, &x, 4); return i < 0 ? (long long) INT32_MIN - i : (long long) i; }
static Diff diff_floats(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d; d.n = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub; std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
        d.nonfinite_a += !std::isfinite(a[i]); d.nonfinite_b += !std::isfinite(b[i]);
        if (ua == ub) continue;
        ++d.bits;
        const double abs = std::fabs((double) a[i] - (double) b[i]), mag = std::max(std::fabs((double) a[i]), std::fabs((double) b[i]));
        d.max_abs = std::max(d.max_abs, abs);
        if (mag > 0) d.max_rel = std::max(d.max_rel, abs / mag);
        d.max_ulp = std::max(d.max_ulp, std::llabs(ordered_bits(a[i]) - ordered_bits(b[i])));
    }
    return d;
}
static std::vector<float> fetch(const float* p, size_t n) { std::vector<float> v(n); CU_RT(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
static void print_diff(int T, const char* what, const char* a_name, const char* b_name, const Diff& d) {
    std::printf("DIFF T=%d %-12s %-34s vs %-34s words %6zu  differing %6zu (%6.2f%%)  max_abs %.3e  max_rel %.3e  max_ulp %lld  nonfinite %zu/%zu\n", T, what, a_name, b_name, d.n, d.bits,
                100.0 * (double) d.bits / (double) std::max<size_t>(d.n, 1), d.max_abs, d.max_rel, d.max_ulp, d.nonfinite_a, d.nonfinite_b);
}

struct DownResult { std::vector<float> part, ssg, lo, inject, rs; };
struct ReadResult { std::vector<float> lo, inject, rs, R, mixed; };

static int compare_outputs(const Options& o, Context& c, bool have_cubin, cudaStream_t s) {
    int unexpected = 0;
    const int masks[3] = {0, 5, 133};
    const char* mask_name[3] = {"upstream_mask0", "upstream_mask5", "upstream_mask133"};
    Work pu[3], po, pc;
    float *d_lo[3], *d_inj[3], *d_rs[3];
    for (int i = 0; i < 3; ++i) { pu[i] = new_work(c.in); d_lo[i] = dev_floats(kTokensMax * LR); d_inj[i] = dev_floats(kTokensMax * HC); d_rs[i] = dev_floats(kTokensMax * HC); }
    po = new_work(c.in); pc = new_work(c.in);
    const WeightSet& ws = c.sets[0];
    for (int T = o.tmin; T <= o.tmax; ++T) {
        std::printf("CORRECTNESS T=%d (apply=1, w_inject on, weight set 0, seed 7)\n", T);
        DownResult up[3];
        for (int i = 0; i < 3; ++i) {   // A
            reset_work(pu[i], c.in);
            const GrMulti m = upstream_multi(T, pu[i], ws, c.in);
            mb_launch_upstream_down(masks[i], T, m, mb_part(pu[i].scratch), mb_ssg(pu[i].scratch, T), s);
            mb_finalize_down<<<1, THREADS, 0, s>>>(m, mb_part(pu[i].scratch), mb_ssg(pu[i].scratch, T), d_lo[i], d_inj[i], d_rs[i]);
            CU_RT(cudaStreamSynchronize(s));
            up[i] = {fetch(mb_part(pu[i].scratch), (size_t) T * HC * PR), fetch(mb_ssg(pu[i].scratch, T), (size_t) T * HC), fetch(d_lo[i], (size_t) T * LR),
                     fetch(d_inj[i], (size_t) T * HC), fetch(d_rs[i], (size_t) T * HC)};
        }
        for (int i = 1; i < 3; ++i) {
            const Diff dp = diff_floats(up[i].part, up[0].part), ds = diff_floats(up[i].ssg, up[0].ssg);
            print_diff(T, "part", mask_name[i], mask_name[0], dp); print_diff(T, "ssg", mask_name[i], mask_name[0], ds);
            unexpected += (dp.bits != 0) + (ds.bits != 0);
        }
        ReadResult ours[2];   // B: 0 = sealed PTX, 1 = cubin
        for (int k = 0; k < (have_cubin ? 2 : 1); ++k) {
            Work& w = k == 0 ? po : pc;
            const OursKernels& kern = k == 0 ? c.ptx : c.cubin;
            reset_work(w, c.in);
            const OursByValue m = ours_multi(T, w, ws, c.in);
            ours_launch(kern.split, m, ours_split_grid(T), 0, s);
            ours_launch(kern.down, m, ours_down_grid(T), ours_down_shared(T), s);
            CU_RT(cudaStreamSynchronize(s));
            ours[k].lo = fetch(w.lo, (size_t) T * LR); ours[k].inject = fetch(w.inject_out, (size_t) T * HC); ours[k].rs = fetch(w.rs, (size_t) T * HC);
        }
        if (have_cubin) {
            const char* a = "ours_sealed_ptx"; const char* b = "ours_nvcc_cubin";
            const Diff dl = diff_floats(ours[0].lo, ours[1].lo), di = diff_floats(ours[0].inject, ours[1].inject), dr = diff_floats(ours[0].rs, ours[1].rs);
            print_diff(T, "lo", a, b, dl); print_diff(T, "inject_out", a, b, di); print_diff(T, "rs", a, b, dr);
            unexpected += (dl.bits != 0) + (di.bits != 0) + (dr.bits != 0);
        }
        for (int i = 0; i < 3; ++i) {   // C
            print_diff(T, "lo", "ours_sealed_ptx", mask_name[i], diff_floats(ours[0].lo, up[i].lo));
            print_diff(T, "inject_out", "ours_sealed_ptx", mask_name[i], diff_floats(ours[0].inject, up[i].inject));
            print_diff(T, "rs", "ours_sealed_ptx", mask_name[i], diff_floats(ours[0].rs, up[i].rs));
        }
        // D: the whole read
        Work& wr = po;
        reset_work(wr, c.in);
        const OursByValue m = ours_multi(T, wr, ws, c.in);
        ours_launch(c.ptx.split, m, ours_split_grid(T), 0, s); ours_launch(c.ptx.down, m, ours_down_grid(T), ours_down_shared(T), s); ours_launch(c.ptx.up8, m, ours_up8_grid(), 0, s);
        CU_RT(cudaStreamSynchronize(s));
        const ReadResult whole_ours{fetch(wr.lo, (size_t) T * LR), fetch(wr.inject_out, (size_t) T * HC), fetch(wr.rs, (size_t) T * HC), fetch(wr.R, (size_t) T * D), fetch(wr.mixed, (size_t) T * N)};
        ReadResult whole_up[3];
        for (int i = 0; i < 3; ++i) {
            reset_work(pu[i], c.in);
            FusedGrArgs a[kTokensMax];
            for (int t = 0; t < T; ++t) a[t] = upstream_args(t, pu[i], ws, c.in);
            fused_gr_v3_pf(masks[i]);
            fused_gr_read_multi(a, T, pu[i].scratch, (void*) s);
            CU_RT(cudaStreamSynchronize(s));
            whole_up[i] = {{}, fetch(pu[i].inject_out, (size_t) T * HC), fetch(pu[i].rs, (size_t) T * HC), fetch(pu[i].R, (size_t) T * D), fetch(pu[i].mixed, (size_t) T * N)};
            print_diff(T, "rs(real up)", "ours_pipeline", mask_name[i], diff_floats(whole_ours.rs, whole_up[i].rs));
            print_diff(T, "inject(real)", "ours_pipeline", mask_name[i], diff_floats(whole_ours.inject, whole_up[i].inject));
            print_diff(T, "R updated", "ours_pipeline", mask_name[i], diff_floats(whole_ours.R, whole_up[i].R));
            print_diff(T, "mixed", "ours_pipeline", mask_name[i], diff_floats(whole_ours.mixed, whole_up[i].mixed));
            if (i > 0) {
                const Diff dm = diff_floats(whole_up[i].mixed, whole_up[0].mixed), dr = diff_floats(whole_up[i].R, whole_up[0].R);
                print_diff(T, "mixed", mask_name[i], mask_name[0], dm); print_diff(T, "R updated", mask_name[i], mask_name[0], dr);
                unexpected += (dm.bits != 0) + (dr.bits != 0);
            }
        }
        const Diff nf = diff_floats(whole_ours.mixed, whole_ours.mixed);
        unexpected += (int) nf.nonfinite_a;
    }
    std::printf("CORRECTNESS summary: %d unexpected (upstream masks not equal to each other, ptx vs cubin differing, or non-finite outputs); ours-vs-upstream differences are data, not counted\n", unexpected);
    return unexpected;
}
