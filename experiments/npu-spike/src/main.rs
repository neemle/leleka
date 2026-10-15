//! Spike: what does the Intel NPU deliver for the matrix products of an LLM prefill?
//!
//! Loads `openvino_c.dll` dynamically, lists the devices, writes small OpenVINO IR models by hand (one
//! MatMul `[M,K] x [N,K]^T`, f16 activations, weights either f16 constants or int8 constants decompressed by
//! Convert+Multiply, the weights-only compression pattern the NPU compiler understands), compiles them for the
//! requested device and times the inference.
//!
//! Run (PATH must contain OpenVINO's runtime/bin/intel64/Release and runtime/3rdparty/tbb/bin):
//!   npu-spike <openvino_c.dll> <work dir> <device> <mode f16|i8> <K> <N> <M,M,...> [iterations]

use libloading::{Library, Symbol};
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt::Write as _;
use std::time::Instant;

#[repr(C)]
struct Shape {
    rank: i64,
    dims: *mut i64,
}
#[repr(C)]
struct Devices {
    devices: *mut *mut c_char,
    size: usize,
}

const F16: u32 = 3;

type ErrFn = unsafe extern "C" fn() -> *const c_char;

fn check(status: i32, what: &str, err: ErrFn) {
    if status != 0 {
        let msg = unsafe {
            let p = err();
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        panic!("{what} failed with status {status}: {msg}");
    }
}

fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let man = b & 0x7FFFFF;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    sign | ((exp as u16) << 10) | ((man >> 13) as u16)
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// IR v11 text and weights for `y = x . w^T`.
fn model(m: usize, k: usize, n: usize, int8: bool, param: bool) -> (String, Vec<u8>) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut bin = Vec::new();
    let mut xml = String::new();
    let dims = |a: usize, b: usize| format!("<dim>{a}</dim><dim>{b}</dim>");
    write!(xml, "<?xml version=\"1.0\"?><net name=\"mm\" version=\"11\"><layers>").unwrap();
    write!(xml, "<layer id=\"0\" name=\"x\" type=\"Parameter\" version=\"opset1\"><data shape=\"{m},{k}\" element_type=\"f16\"/><output><port id=\"0\" precision=\"FP16\" names=\"x\">{}</port></output></layer>", dims(m, k)).unwrap();
    let weight_out;
    let mut edges = String::new();
    if int8 {
        let size = n * k;
        bin.extend((0..size).map(|_| rng.next() as u8));
        if param {
            write!(xml, "<layer id=\"1\" name=\"w\" type=\"Parameter\" version=\"opset1\"><data shape=\"{n},{k}\" element_type=\"i8\"/><output><port id=\"0\" precision=\"I8\" names=\"w\">{}</port></output></layer>", dims(n, k)).unwrap();
        } else {
            write!(xml, "<layer id=\"1\" name=\"w\" type=\"Const\" version=\"opset1\"><data element_type=\"i8\" shape=\"{n},{k}\" offset=\"0\" size=\"{size}\"/><output><port id=\"0\" precision=\"I8\">{}</port></output></layer>", dims(n, k)).unwrap();
        }
        write!(xml, "<layer id=\"2\" name=\"wc\" type=\"Convert\" version=\"opset1\"><data destination_type=\"f16\"/><input><port id=\"0\" precision=\"I8\">{}</port></input><output><port id=\"1\" precision=\"FP16\">{}</port></output></layer>", dims(n, k), dims(n, k)).unwrap();
        let off = bin.len();
        for _ in 0..n {
            bin.extend_from_slice(&f32_to_f16(0.0005).to_le_bytes());
        }
        write!(xml, "<layer id=\"3\" name=\"s\" type=\"Const\" version=\"opset1\"><data element_type=\"f16\" shape=\"{n},1\" offset=\"{off}\" size=\"{}\"/><output><port id=\"0\" precision=\"FP16\">{}</port></output></layer>", n * 2, dims(n, 1)).unwrap();
        write!(xml, "<layer id=\"4\" name=\"wd\" type=\"Multiply\" version=\"opset1\"><data auto_broadcast=\"numpy\"/><input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input><output><port id=\"2\" precision=\"FP16\">{}</port></output></layer>", dims(n, k), dims(n, 1), dims(n, k)).unwrap();
        write!(edges, "<edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/><edge from-layer=\"2\" from-port=\"1\" to-layer=\"4\" to-port=\"0\"/><edge from-layer=\"3\" from-port=\"0\" to-layer=\"4\" to-port=\"1\"/>").unwrap();
        weight_out = (4, 2);
    } else {
        let size = n * k * 2;
        for _ in 0..n * k {
            let v = ((rng.next() % 2001) as f32 - 1000.0) * 1e-5;
            bin.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        if param {
            write!(xml, "<layer id=\"1\" name=\"w\" type=\"Parameter\" version=\"opset1\"><data shape=\"{n},{k}\" element_type=\"f16\"/><output><port id=\"0\" precision=\"FP16\" names=\"w\">{}</port></output></layer>", dims(n, k)).unwrap();
        } else {
            write!(xml, "<layer id=\"1\" name=\"w\" type=\"Const\" version=\"opset1\"><data element_type=\"f16\" shape=\"{n},{k}\" offset=\"0\" size=\"{size}\"/><output><port id=\"0\" precision=\"FP16\">{}</port></output></layer>", dims(n, k)).unwrap();
        }
        weight_out = (1, 0);
    }
    write!(xml, "<layer id=\"5\" name=\"mm\" type=\"MatMul\" version=\"opset1\"><data transpose_a=\"false\" transpose_b=\"true\"/><input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input><output><port id=\"2\" precision=\"FP16\" names=\"y\">{}</port></output></layer>", dims(m, k), dims(n, k), dims(m, n)).unwrap();
    write!(xml, "<layer id=\"6\" name=\"y_out\" type=\"Result\" version=\"opset1\"><input><port id=\"0\" precision=\"FP16\">{}</port></input></layer>", dims(m, n)).unwrap();
    write!(xml, "</layers><edges>{edges}<edge from-layer=\"0\" from-port=\"0\" to-layer=\"5\" to-port=\"0\"/><edge from-layer=\"{}\" from-port=\"{}\" to-layer=\"5\" to-port=\"1\"/><edge from-layer=\"5\" from-port=\"2\" to-layer=\"6\" to-port=\"0\"/></edges></net>", weight_out.0, weight_out.1).unwrap();
    (xml, bin)
}

/// Group-scaled variant (the layout of block-quantized weights): int8 weights `[n, k/32, 32]` and f16 scales
/// `[n, k/32, 1]`, both runtime inputs (index 1 and 2), decompressed and reshaped to `[n, k]` before the MatMul.
fn model_group(m: usize, k: usize, n: usize, mx: bool) -> (String, Vec<u8>) {
    let (wt, wp, st, sp) = if mx { ("f4e2m1", "F4E2M1", "f8e8m0", "F8E8M0") } else { ("i8", "I8", "f16", "FP16") };
    let g = k / 32;
    let mut bin = Vec::new();
    bin.extend_from_slice(&(n as i64).to_le_bytes());
    bin.extend_from_slice(&(k as i64).to_le_bytes());
    let d2 = |a: usize, b: usize| format!("<dim>{a}</dim><dim>{b}</dim>");
    let d3 = |a: usize, b: usize, c: usize| format!("<dim>{a}</dim><dim>{b}</dim><dim>{c}</dim>");
    let mut xml = String::new();
    write!(xml, "<?xml version=\"1.0\"?><net name=\"mmg\" version=\"11\"><layers>").unwrap();
    write!(xml, "<layer id=\"0\" name=\"x\" type=\"Parameter\" version=\"opset1\"><data shape=\"{m},{k}\" element_type=\"f16\"/><output><port id=\"0\" precision=\"FP16\" names=\"x\">{}</port></output></layer>", d2(m, k)).unwrap();
    write!(xml, "<layer id=\"1\" name=\"w\" type=\"Parameter\" version=\"opset1\"><data shape=\"{n},{g},32\" element_type=\"{wt}\"/><output><port id=\"0\" precision=\"{wp}\" names=\"w\">{}</port></output></layer>", d3(n, g, 32)).unwrap();
    write!(xml, "<layer id=\"2\" name=\"wc\" type=\"Convert\" version=\"opset1\"><data destination_type=\"f16\"/><input><port id=\"0\" precision=\"{wp}\">{}</port></input><output><port id=\"1\" precision=\"FP16\">{}</port></output></layer>", d3(n, g, 32), d3(n, g, 32)).unwrap();
    write!(xml, "<layer id=\"3\" name=\"s\" type=\"Parameter\" version=\"opset1\"><data shape=\"{n},{g},1\" element_type=\"{st}\"/><output><port id=\"0\" precision=\"{sp}\" names=\"s\">{}</port></output></layer>", d3(n, g, 1)).unwrap();
    if mx {
        write!(xml, "<layer id=\"9\" name=\"sc\" type=\"Convert\" version=\"opset1\"><data destination_type=\"f16\"/><input><port id=\"0\" precision=\"F8E8M0\">{}</port></input><output><port id=\"1\" precision=\"FP16\">{}</port></output></layer>", d3(n, g, 1), d3(n, g, 1)).unwrap();
    }
    write!(xml, "<layer id=\"4\" name=\"wd\" type=\"Multiply\" version=\"opset1\"><data auto_broadcast=\"numpy\"/><input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input><output><port id=\"2\" precision=\"FP16\">{}</port></output></layer>", d3(n, g, 32), d3(n, g, 1), d3(n, g, 32)).unwrap();
    write!(xml, "<layer id=\"7\" name=\"shape\" type=\"Const\" version=\"opset1\"><data element_type=\"i64\" shape=\"2\" offset=\"0\" size=\"16\"/><output><port id=\"0\" precision=\"I64\"><dim>2</dim></port></output></layer>").unwrap();
    write!(xml, "<layer id=\"8\" name=\"wr\" type=\"Reshape\" version=\"opset1\"><data special_zero=\"false\"/><input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"I64\"><dim>2</dim></port></input><output><port id=\"2\" precision=\"FP16\">{}</port></output></layer>", d3(n, g, 32), d2(n, k)).unwrap();
    write!(xml, "<layer id=\"5\" name=\"mm\" type=\"MatMul\" version=\"opset1\"><data transpose_a=\"false\" transpose_b=\"true\"/><input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input><output><port id=\"2\" precision=\"FP16\" names=\"y\">{}</port></output></layer>", d2(m, k), d2(n, k), d2(m, n)).unwrap();
    write!(xml, "<layer id=\"6\" name=\"y_out\" type=\"Result\" version=\"opset1\"><input><port id=\"0\" precision=\"FP16\">{}</port></input></layer>", d2(m, n)).unwrap();
    let scale_edge = if mx {
        "<edge from-layer=\"3\" from-port=\"0\" to-layer=\"9\" to-port=\"0\"/><edge from-layer=\"9\" from-port=\"1\" to-layer=\"4\" to-port=\"1\"/>"
    } else {
        "<edge from-layer=\"3\" from-port=\"0\" to-layer=\"4\" to-port=\"1\"/>"
    };
    write!(xml, "</layers><edges><edge from-layer=\"1\" from-port=\"0\" to-layer=\"2\" to-port=\"0\"/><edge from-layer=\"2\" from-port=\"1\" to-layer=\"4\" to-port=\"0\"/>{scale_edge}<edge from-layer=\"4\" from-port=\"2\" to-layer=\"8\" to-port=\"0\"/><edge from-layer=\"7\" from-port=\"0\" to-layer=\"8\" to-port=\"1\"/><edge from-layer=\"0\" from-port=\"0\" to-layer=\"5\" to-port=\"0\"/><edge from-layer=\"8\" from-port=\"2\" to-layer=\"5\" to-port=\"1\"/><edge from-layer=\"5\" from-port=\"2\" to-layer=\"6\" to-port=\"0\"/></edges></net>").unwrap();
    (xml, bin)
}

macro_rules! sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let s: Symbol<$ty> = unsafe { $lib.get($name.as_bytes()) }.expect(concat!("missing ", $name));
        *s
    }};
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("usage: npu-spike <openvino_c.dll> <work dir> <device> <f16|i8|i8p> <K> <N> <M,M,...> [iterations]");
        std::process::exit(2);
    }
    let lib = unsafe { Library::new(&a[1]) }.expect("load openvino_c.dll");
    let work = std::path::PathBuf::from(&a[2]);
    let device = CString::new(a[3].as_str()).unwrap();
    let int8 = a[4] == "i8" || a[4] == "i8p";
    let f16p = a[4] == "f16p";
    let param = a[4] == "i8p" || f16p;
    let mx = a[4] == "mx";
    let group = a[4] == "i8g" || mx;
    let (k, n): (usize, usize) = (a[5].parse().unwrap(), a[6].parse().unwrap());
    let ms: Vec<usize> = a[7].split(',').map(|s| s.parse().unwrap()).collect();
    let iters: usize = a.get(8).and_then(|s| s.parse().ok()).unwrap_or(20);

    let err: ErrFn = sym!(lib, "ov_get_last_err_msg", ErrFn);
    let core_create = sym!(lib, "ov_core_create", unsafe extern "C" fn(*mut *mut c_void) -> i32);
    let get_devices = sym!(
        lib,
        "ov_core_get_available_devices",
        unsafe extern "C" fn(*const c_void, *mut Devices) -> i32
    );
    let get_property = sym!(
        lib,
        "ov_core_get_property",
        unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_char) -> i32
    );
    let read_model = sym!(
        lib,
        "ov_core_read_model",
        unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_void) -> i32
    );
    let compile = sym!(
        lib,
        "ov_core_compile_model",
        unsafe extern "C" fn(*const c_void, *const c_void, *const c_char, usize, *mut *mut c_void, ...) -> i32
    );
    let new_request = sym!(
        lib,
        "ov_compiled_model_create_infer_request",
        unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32
    );
    let shape_create = sym!(
        lib,
        "ov_shape_create",
        unsafe extern "C" fn(i64, *const i64, *mut Shape) -> i32
    );
    let tensor_create = sym!(
        lib,
        "ov_tensor_create",
        unsafe extern "C" fn(u32, Shape, *mut *mut c_void) -> i32
    );
    let tensor_data = sym!(
        lib,
        "ov_tensor_data",
        unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32
    );
    let set_input = sym!(
        lib,
        "ov_infer_request_set_input_tensor_by_index",
        unsafe extern "C" fn(*mut c_void, usize, *const c_void) -> i32
    );
    let infer = sym!(
        lib,
        "ov_infer_request_infer",
        unsafe extern "C" fn(*mut c_void) -> i32
    );
    let free_str = sym!(lib, "ov_free", unsafe extern "C" fn(*const c_char));
    let get_output = sym!(
        lib,
        "ov_infer_request_get_output_tensor_by_index",
        unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> i32
    );

    unsafe {
        let mut core = std::ptr::null_mut();
        check(core_create(&mut core), "ov_core_create", err);
        let mut devs = Devices { devices: std::ptr::null_mut(), size: 0 };
        check(get_devices(core, &mut devs), "get_available_devices", err);
        for i in 0..devs.size {
            let name = CStr::from_ptr(*devs.devices.add(i)).to_string_lossy().into_owned();
            let mut full = std::ptr::null_mut();
            let key = CString::new("FULL_DEVICE_NAME").unwrap();
            let dn = CString::new(name.as_str()).unwrap();
            if get_property(core, dn.as_ptr(), key.as_ptr(), &mut full) == 0 {
                println!("device {name}: {}", CStr::from_ptr(full).to_string_lossy());
                free_str(full);
            } else {
                println!("device {name}");
            }
        }
        println!("mode {} K={k} N={n}, {iters} iterations", a[4]);
        println!("{:>6} {:>10} {:>10} {:>10} {:>8}", "M", "compile s", "first ms", "ms/infer", "TOPS");
        for m in ms {
            let (xml, bin) = if group { model_group(m, k, n, mx) } else { model(m, k, n, int8, param) };
            let xml_path = work.join(format!("mm_{}_{m}.xml", a[4]));
            let bin_path = work.join(format!("mm_{}_{m}.bin", a[4]));
            std::fs::write(&xml_path, xml).unwrap();
            std::fs::write(&bin_path, bin).unwrap();
            let xp = CString::new(xml_path.to_str().unwrap()).unwrap();
            let bp = CString::new(bin_path.to_str().unwrap()).unwrap();
            let mut mdl = std::ptr::null_mut();
            check(read_model(core, xp.as_ptr(), bp.as_ptr(), &mut mdl), "read_model", err);
            let t = Instant::now();
            let mut compiled = std::ptr::null_mut();
            check(compile(core, mdl, device.as_ptr(), 0usize, &mut compiled), "compile_model", err);
            let compile_s = t.elapsed().as_secs_f64();
            let mut req = std::ptr::null_mut();
            check(new_request(compiled, &mut req), "create_infer_request", err);
            let dims = [m as i64, k as i64];
            let mut shape = Shape { rank: 0, dims: std::ptr::null_mut() };
            check(shape_create(2, dims.as_ptr(), &mut shape), "shape_create", err);
            let mut tensor = std::ptr::null_mut();
            check(tensor_create(F16, shape, &mut tensor), "tensor_create", err);
            let mut data = std::ptr::null_mut();
            check(tensor_data(tensor, &mut data), "tensor_data", err);
            let slice = std::slice::from_raw_parts_mut(data as *mut u16, m * k);
            let mut rng = Rng(7);
            for v in slice.iter_mut() {
                *v = f32_to_f16(((rng.next() % 2001) as f32 - 1000.0) * 1e-3);
            }
            check(set_input(req, 0, tensor), "set_input", err);
            let mut last_w: *mut c_void = std::ptr::null_mut();
            let mut last_s: *mut c_void = std::ptr::null_mut();
            let last_x: *mut c_void = data;
            let qmax: i32 = std::env::var("SPIKE_QMAX").ok().and_then(|s| s.parse().ok()).unwrap_or(127);
            let wide = std::env::var_os("SPIKE_WIDE_SCALES").is_some();
            let tiny = std::env::var_os("SPIKE_TINY_SCALES").is_some();
            if group {
                let g = k / 32;
                let make = |elem: u32, dims: &[i64]| {
                    let mut sh = Shape { rank: 0, dims: std::ptr::null_mut() };
                    check(shape_create(dims.len() as i64, dims.as_ptr(), &mut sh), "shape_create", err);
                    let mut t = std::ptr::null_mut();
                    check(tensor_create(elem, sh, &mut t), "tensor_create", err);
                    let mut d = std::ptr::null_mut();
                    check(tensor_data(t, &mut d), "tensor_data", err);
                    (t, d)
                };
                let (wt, wd) = make(if mx { 24 } else { 7 }, &[n as i64, g as i64, 32]);
                let wbytes = if mx { n * k / 2 } else { n * k };
                let ws = std::slice::from_raw_parts_mut(wd as *mut u8, wbytes);
                for v in ws.iter_mut() {
                    *v = if mx { rng.next() as u8 } else { (((rng.next() % (2 * qmax as u64 + 1)) as i32) - qmax) as i8 as u8 };
                }
                last_w = wd;
                check(set_input(req, 1, wt), "set_input w", err);
                let (st, sd) = make(if mx { 25 } else { 3 }, &[n as i64, g as i64, 1]);
                if mx {
                    let ss = std::slice::from_raw_parts_mut(sd as *mut u8, n * g);
                    for v in ss.iter_mut() {
                        *v = 120 + (rng.next() % 6) as u8;
                    }
                } else {
                    let ss = std::slice::from_raw_parts_mut(sd as *mut u16, n * g);
                    for v in ss.iter_mut() {
                        *v = if tiny { 1 + (rng.next() % 1000) as u16 } else if wide { f32_to_f16(2f32.powi(-14 + (rng.next() % 7) as i32) * (1.0 + (rng.next() % 100) as f32 / 100.0)) } else { f32_to_f16(0.0005) };
                    }
                }
                last_s = sd;
                check(set_input(req, 2, st), "set_input s", err);
            }
            if param {
                let wdims = [n as i64, k as i64];
                let mut wshape = Shape { rank: 0, dims: std::ptr::null_mut() };
                check(shape_create(2, wdims.as_ptr(), &mut wshape), "shape_create", err);
                let mut wt = std::ptr::null_mut();
                check(tensor_create(if f16p { 3 } else { 7 }, wshape, &mut wt), "tensor_create w", err);
                let mut wd = std::ptr::null_mut();
                check(tensor_data(wt, &mut wd), "tensor_data", err);
                let ws = std::slice::from_raw_parts_mut(wd as *mut u8, n * k);
                for v in ws.iter_mut() {
                    *v = rng.next() as u8;
                }
                check(set_input(req, 1, wt), "set_input weights", err);
            }
            let t = Instant::now();
            check(infer(req), "first infer", err);
            let first = t.elapsed().as_secs_f64() * 1e3;
            if group && !mx && std::env::var_os("SPIKE_ACCURACY").is_some() {
                // reference in f64 from the very bytes handed to the device
                let g = k / 32;
                let qmax: i32 = std::env::var("SPIKE_QMAX").ok().and_then(|s| s.parse().ok()).unwrap_or(127);
                let _ = qmax;
                let mut out_t = std::ptr::null_mut();
                check(get_output(req, 0, &mut out_t), "get_output", err);
                let mut od = std::ptr::null_mut();
                check(tensor_data(out_t, &mut od), "tensor_data", err);
                let y = std::slice::from_raw_parts(od as *const u16, m * n);
                let h2f = |b: u16| {
                    let e = i32::from((b >> 10) & 31);
                    let man = f64::from(b & 1023);
                    let s = if b & 0x8000 != 0 { -1.0 } else { 1.0 };
                    s * if e == 0 { man * 2f64.powi(-24) } else { (1.0 + man / 1024.0) * 2f64.powi(e - 15) }
                };
                let wsl = std::slice::from_raw_parts(last_w as *const u8, n * k);
                let ssl = std::slice::from_raw_parts(last_s as *const u16, n * g);
                let xsl = std::slice::from_raw_parts(last_x as *const u16, m * k);
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..m.min(8) {
                    for c in 0..n {
                        let mut acc = 0f64;
                        for gi in 0..g {
                            let sc = h2f(ssl[c * g + gi]);
                            let mut part = 0f64;
                            for j in 0..32 {
                                part += h2f(xsl[r * k + gi * 32 + j]) * f64::from(wsl[(c * g + gi) * 32 + j] as i8);
                            }
                            acc += sc * part;
                        }
                        let got = h2f(y[r * n + c]);
                        num += (got - acc) * (got - acc);
                        den += acc * acc;
                    }
                }
                println!("       accuracy: relative rms error {:.2e} (first {} rows)", (num / den).sqrt(), m.min(8));
            }
            let t = Instant::now();
            for _ in 0..iters {
                check(infer(req), "infer", err);
            }
            let per = t.elapsed().as_secs_f64() / iters as f64;
            let tops = 2.0 * m as f64 * k as f64 * n as f64 / per / 1e12;
            println!("{m:>6} {compile_s:>10.2} {first:>10.2} {:>10.3} {tops:>8.2}", per * 1e3);
        }
    }
}
