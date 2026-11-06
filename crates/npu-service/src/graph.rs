//! The one graph the service runs: `y[m][n] = x[m][k] . (w[n][g][32] * s[n][g][1] reshaped to [n][k])^T`,
//! all half precision on the NPU, with the int8 weights and their group scales as run-time inputs
//! (input 0 `x`, input 1 `w`, input 2 `s`; one output `y`).
//!
//! Measured on the reference NPU (docs/npu-service.md): this form reaches about 1.0 TOPS at 256 rows and 1.6 at
//! 1024 for a 2880 x 2880 weight, against 2.3 to 3.1 for per-channel scales, which cannot represent the
//! per-block scales exactly.

use std::fmt::Write as _;

/// Two `<dim>` elements.
fn d2(a: usize, b: usize) -> String {
    format!("<dim>{a}</dim><dim>{b}</dim>")
}

/// Three `<dim>` elements.
fn d3(a: usize, b: usize, c: usize) -> String {
    format!("<dim>{a}</dim><dim>{b}</dim><dim>{c}</dim>")
}

/// Layer 0: the activations `x[m][k]`.
fn layer_x(m: usize, k: usize) -> String {
    format!(
        concat!(
            "<layer id=\"0\" name=\"x\" type=\"Parameter\" version=\"opset1\">",
            "<data shape=\"{m},{k}\" element_type=\"f16\"/>",
            "<output><port id=\"0\" precision=\"FP16\" names=\"x\">{}</port></output></layer>"
        ),
        d2(m, k),
        m = m,
        k = k
    )
}

/// Layer 1: the int8 weights `w[n][g][32]`.
fn layer_w(n: usize, g: usize) -> String {
    format!(
        concat!(
            "<layer id=\"1\" name=\"w\" type=\"Parameter\" version=\"opset1\">",
            "<data shape=\"{n},{g},32\" element_type=\"i8\"/>",
            "<output><port id=\"0\" precision=\"I8\" names=\"w\">{}</port></output></layer>"
        ),
        d3(n, g, 32),
        n = n,
        g = g
    )
}

/// Layer 2: the weights converted to half precision.
fn layer_convert(n: usize, g: usize) -> String {
    format!(
        concat!(
            "<layer id=\"2\" name=\"wc\" type=\"Convert\" version=\"opset1\"><data destination_type=\"f16\"/>",
            "<input><port id=\"0\" precision=\"I8\">{}</port></input>",
            "<output><port id=\"1\" precision=\"FP16\">{}</port></output></layer>"
        ),
        d3(n, g, 32),
        d3(n, g, 32)
    )
}

/// Layer 3: the group scales `s[n][g][1]`.
fn layer_scales(n: usize, g: usize) -> String {
    format!(
        concat!(
            "<layer id=\"3\" name=\"s\" type=\"Parameter\" version=\"opset1\">",
            "<data shape=\"{n},{g},1\" element_type=\"f16\"/>",
            "<output><port id=\"0\" precision=\"FP16\" names=\"s\">{}</port></output></layer>"
        ),
        d3(n, g, 1),
        n = n,
        g = g
    )
}

/// Layer 4: the weights times their scales.
fn layer_dequantize(n: usize, g: usize) -> String {
    format!(
        concat!(
            "<layer id=\"4\" name=\"wd\" type=\"Multiply\" version=\"opset1\"><data auto_broadcast=\"numpy\"/>",
            "<input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input>",
            "<output><port id=\"2\" precision=\"FP16\">{}</port></output></layer>"
        ),
        d3(n, g, 32),
        d3(n, g, 1),
        d3(n, g, 32)
    )
}

/// Layer 7: the constant reshape target `[n, k]`.
const LAYER_SHAPE: &str = concat!(
    "<layer id=\"7\" name=\"shape\" type=\"Const\" version=\"opset1\">",
    "<data element_type=\"i64\" shape=\"2\" offset=\"0\" size=\"16\"/>",
    "<output><port id=\"0\" precision=\"I64\"><dim>2</dim></port></output></layer>"
);

/// Layer 8: the dequantized weights reshaped to `[n][k]`.
fn layer_reshape(n: usize, g: usize, k: usize) -> String {
    format!(
        concat!(
            "<layer id=\"8\" name=\"wr\" type=\"Reshape\" version=\"opset1\"><data special_zero=\"false\"/>",
            "<input><port id=\"0\" precision=\"FP16\">{}</port>",
            "<port id=\"1\" precision=\"I64\"><dim>2</dim></port></input>",
            "<output><port id=\"2\" precision=\"FP16\">{}</port></output></layer>"
        ),
        d3(n, g, 32),
        d2(n, k)
    )
}

/// Layer 5: `y = x . w^T`.
fn layer_matmul(m: usize, k: usize, n: usize) -> String {
    format!(
        concat!(
            "<layer id=\"5\" name=\"mm\" type=\"MatMul\" version=\"opset1\">",
            "<data transpose_a=\"false\" transpose_b=\"true\"/>",
            "<input><port id=\"0\" precision=\"FP16\">{}</port><port id=\"1\" precision=\"FP16\">{}</port></input>",
            "<output><port id=\"2\" precision=\"FP16\" names=\"y\">{}</port></output></layer>"
        ),
        d2(m, k),
        d2(n, k),
        d2(m, n)
    )
}

/// Layer 6: the result.
fn layer_result(m: usize, n: usize) -> String {
    format!(
        concat!(
            "<layer id=\"6\" name=\"y_out\" type=\"Result\" version=\"opset1\">",
            "<input><port id=\"0\" precision=\"FP16\">{}</port></input></layer>"
        ),
        d2(m, n)
    )
}

/// The edges: (from layer, from port, to layer, to port).
const EDGES: [(u32, u32, u32, u32); 8] = [
    (1, 0, 2, 0),
    (2, 1, 4, 0),
    (3, 0, 4, 1),
    (4, 2, 8, 0),
    (7, 0, 8, 1),
    (0, 0, 5, 0),
    (8, 2, 5, 1),
    (5, 2, 6, 0),
];

/// The IR (v11) text and its constant bytes (the reshape target `[n, k]` as two little-endian i64).
pub fn matmul_ir(m: usize, k: usize, n: usize) -> (String, Vec<u8>) {
    assert!(k.is_multiple_of(32), "k must be a multiple of 32");
    let g = k / 32;
    let mut bin = Vec::with_capacity(16);
    bin.extend_from_slice(&(n as i64).to_le_bytes());
    bin.extend_from_slice(&(k as i64).to_le_bytes());
    let mut xml = String::from("<?xml version=\"1.0\"?><net name=\"mm\" version=\"11\"><layers>");
    xml.push_str(&layer_x(m, k));
    xml.push_str(&layer_w(n, g));
    xml.push_str(&layer_convert(n, g));
    xml.push_str(&layer_scales(n, g));
    xml.push_str(&layer_dequantize(n, g));
    xml.push_str(LAYER_SHAPE);
    xml.push_str(&layer_reshape(n, g, k));
    xml.push_str(&layer_matmul(m, k, n));
    xml.push_str(&layer_result(m, n));
    xml.push_str("</layers><edges>");
    for (from, from_port, to, to_port) in EDGES {
        write!(
            xml,
            "<edge from-layer=\"{from}\" from-port=\"{from_port}\" to-layer=\"{to}\" to-port=\"{to_port}\"/>"
        )
        .unwrap();
    }
    xml.push_str("</edges></net>");
    (xml, bin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ir_names_the_shapes_and_the_reshape_constant() {
        let (xml, bin) = matmul_ir(64, 2880, 512);
        assert!(xml.contains("shape=\"64,2880\""));
        assert!(xml.contains("shape=\"512,90,32\""));
        assert!(xml.contains("shape=\"512,90,1\""));
        assert_eq!(bin.len(), 16);
        assert_eq!(i64::from_le_bytes(bin[..8].try_into().unwrap()), 512);
        assert_eq!(i64::from_le_bytes(bin[8..].try_into().unwrap()), 2880);
        assert_eq!(xml.matches("<edge ").count(), 8);
    }
}
