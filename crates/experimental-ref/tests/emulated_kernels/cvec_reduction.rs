//! The cvec kernel against its reduction-tree twin.

#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------ control vector

#[test]
fn cvec_kernel_matches_the_reduction_tree_twin() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["cvec"];
    let (n, hc, t_count, layer, l) = (
        f["n"].as_u64().unwrap() as usize,
        f["hc"].as_u64().unwrap() as usize,
        f["T"].as_u64().unwrap() as usize,
        f["layer"].as_u64().unwrap() as usize,
        f["L"].as_u64().unwrap() as usize,
    );
    let unit = hex_f32(f["unit"].as_str().unwrap());
    let add_dir = hex_f32(f["add_dir"].as_str().unwrap());
    let r0 = hex_f32(f["r0"].as_str().unwrap());
    let bo = hex_f32(f["bo"].as_str().unwrap());
    let inj = hex_f32(f["inj"].as_str().unwrap());
    // regenerate and cross-check the inputs
    let mut g = Lcg::new(71);
    let v: Vec<f32> = (0..n).map(|_| g.soft()).collect();
    assert_eq!(
        v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        add_dir.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let r_ld = hc * n;
    let table = |mode: CvecMode, dirv: &[f32], s_val: f32| {
        let mut dir = vec![0.0f32; l * n];
        let mut s = vec![0.0f32; l];
        dir[layer * n..(layer + 1) * n].copy_from_slice(dirv);
        s[layer] = s_val;
        let steered = s.iter().map(|x| *x != 0.0).collect();
        CvecTables {
            dir,
            s,
            mode,
            first: 1,
            last: l as i64 - 1,
            n_embd: n as i64,
            hc: hc as i64,
            steered,
            summary: String::new(),
        }
    };
    let run = |t: &CvecTables, on: bool, layer_used: usize, write: bool| {
        let mut r = r0.clone();
        let pending = if write { Some((&bo[..], n, &inj[..], hc)) } else { None };
        cvec::apply(&mut r, t, on, layer_used, t_count, r_ld, pending);
        r
    };
    let cases: [(&str, Vec<f32>, bool); 8] = [
        (
            "project_s1",
            run(&table(CvecMode::Project, &unit, 1.0), true, layer, false),
            false,
        ),
        (
            "project_s2",
            run(&table(CvecMode::Project, &unit, 2.0), true, layer, false),
            false,
        ),
        (
            "add",
            run(&table(CvecMode::Add, &add_dir, 1.0), true, layer, false),
            false,
        ),
        (
            "off",
            run(&table(CvecMode::Project, &unit, 1.0), false, layer, false),
            false,
        ),
        (
            "off_write",
            run(&table(CvecMode::Project, &unit, 1.0), false, layer, true),
            true,
        ),
        (
            "project_write",
            run(&table(CvecMode::Project, &unit, 1.0), true, layer, true),
            true,
        ),
        (
            "add_write",
            run(&table(CvecMode::Add, &add_dir, 1.0), true, layer, true),
            true,
        ),
        (
            "no_direction_layer",
            run(&table(CvecMode::Project, &unit, 1.0), true, 1, false),
            false,
        ),
    ];
    for (name, got, uses_sigmoid) in cases {
        if !uses_sigmoid {
            // no exp involved: bit-exact, including the dot reduction tree
            assert_hex_eq(name, &f32_bytes(&got), &f[name]);
        } else {
            // the pending write evaluates sigmoid(): libm expf here, the device's __expf there. The harness and
            // this test both use the platform libm, so they agree to a few ULP, not necessarily bit for bit.
            let want = hex_f32(f[name].as_str().unwrap());
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs() / b.abs().max(1.0));
            }
            assert!(worst < 1e-5, "{name}: worst relative difference {worst}");
        }
    }
    assert_eq!(f32_bytes(&r0), f32_bytes(&hex_f32(f["r0"].as_str().unwrap())));
}
