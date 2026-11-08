//! The cvec kernel against its reduction-tree twin.

#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------ control vector

/// The fixture's geometry and inputs.
struct CvecCase {
    n: usize,
    hc: usize,
    t_count: usize,
    layer: usize,
    l: usize,
    unit: Vec<f32>,
    add_dir: Vec<f32>,
    r0: Vec<f32>,
    bo: Vec<f32>,
    inj: Vec<f32>,
}

impl CvecCase {
    fn new(f: &serde_json::Value) -> Self {
        let dim = |key: &str| f[key].as_u64().unwrap() as usize;
        let hex = |key: &str| hex_f32(f[key].as_str().unwrap());
        let case = Self {
            n: dim("n"),
            hc: dim("hc"),
            t_count: dim("T"),
            layer: dim("layer"),
            l: dim("L"),
            unit: hex("unit"),
            add_dir: hex("add_dir"),
            r0: hex("r0"),
            bo: hex("bo"),
            inj: hex("inj"),
        };
        // regenerate and cross-check the inputs
        let mut g = Lcg::new(71);
        let v: Vec<f32> = (0..case.n).map(|_| g.soft()).collect();
        assert_eq!(
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            case.add_dir.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        case
    }

    /// Tables steering `self.layer` with `dirv` and scale `s_val`.
    fn table(&self, mode: CvecMode, dirv: &[f32], s_val: f32) -> CvecTables {
        let (n, l, layer) = (self.n, self.l, self.layer);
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
            hc: self.hc as i64,
            steered,
            summary: String::new(),
        }
    }

    /// The residual after one `apply` of the case's table `spec` on layer `layer_used`.
    fn run(&self, spec: &CaseSpec, layer_used: usize) -> Vec<f32> {
        let dirv = if spec.table.unit { &self.unit } else { &self.add_dir };
        let t = self.table(spec.table.mode, dirv, spec.table.scale);
        let mut r = self.r0.clone();
        let pending = if spec.write { Some((&self.bo[..], self.n, &self.inj[..], self.hc)) } else { None };
        let rows = cvec::CvecRows { residual: &mut r, row_count: self.t_count, row_stride: self.hc * self.n };
        cvec::apply(rows, &t, spec.on, layer_used, pending);
        r
    }
}

/// One case: the table (mode, which direction, scale), whether steering is on, and whether a write is pending.
struct CaseSpec {
    name: &'static str,
    table: TableSpec,
    on: bool,
    write: bool,
}

/// The table of a case: its mode, whether it steers with the unit direction, and the scale.
struct TableSpec {
    mode: CvecMode,
    unit: bool,
    scale: f32,
}

/// The table of a test case from its mode, direction and scale.
const fn table_spec(mode: CvecMode, unit: bool, scale: f32) -> TableSpec {
    TableSpec { mode, unit, scale }
}

/// One case of the fixture from its name, table, steering flag and pending-write flag.
const fn spec(name: &'static str, table: TableSpec, on: bool, write: bool) -> CaseSpec {
    CaseSpec { name, table, on, write }
}

/// The eight cases of the fixture; the last one runs on layer 1, which has no direction.
fn case_specs() -> [CaseSpec; 8] {
    [
        spec("project_s1", table_spec(CvecMode::Project, true, 1.0), true, false),
        spec("project_s2", table_spec(CvecMode::Project, true, 2.0), true, false),
        spec("add", table_spec(CvecMode::Add, false, 1.0), true, false),
        spec("off", table_spec(CvecMode::Project, true, 1.0), false, false),
        spec("off_write", table_spec(CvecMode::Project, true, 1.0), false, true),
        spec("project_write", table_spec(CvecMode::Project, true, 1.0), true, true),
        spec("add_write", table_spec(CvecMode::Add, false, 1.0), true, true),
        spec("no_direction_layer", table_spec(CvecMode::Project, true, 1.0), true, false),
    ]
}

#[test]
fn cvec_kernel_matches_the_reduction_tree_twin() {
    let fx = fixture("emulated_kernels.json");
    let f = &fx["cvec"];
    let case = CvecCase::new(f);
    for spec in case_specs() {
        let layer_used = if spec.name == "no_direction_layer" { 1 } else { case.layer };
        let got = case.run(&spec, layer_used);
        let name = spec.name;
        if !spec.write {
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
    assert_eq!(f32_bytes(&case.r0), f32_bytes(&hex_f32(f["r0"].as_str().unwrap())));
}
