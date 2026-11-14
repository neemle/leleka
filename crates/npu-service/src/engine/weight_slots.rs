//! The weights side of the NPU engine: reading a Q8_0 or MXFP4 matrix (or one expert of a stacked tensor) from the
//! model file, planning which matrices a product needs, and filling the compiled slot pairs with them, compiling a
//! graph on first use of a shape.

use super::{
    BUCKETS, Element, Engine, Format, GROUP, Key, Matrix, Pair, Plan, Product, Runtime, Slot, Tensor, TensorType,
    Weights, expand, graph,
};

impl Weights {
    pub(super) fn matrix(&self, name: &str, expert: Option<usize>) -> Result<Matrix<'_>, String> {
        let info = self
            .gguf
            .tensor(name)
            .ok_or_else(|| format!("the model has no tensor {name}"))?;
        let format = match info.tensor_type {
            TensorType::Q8_0 => Format::Q8_0,
            TensorType::Mxfp4 => Format::Mxfp4,
            other => {
                return Err(format!(
                    "{name} is {other:?}; only Q8_0 and MXFP4 weights are supported"
                ));
            }
        };
        let k = *info.dims.first().ok_or("a tensor without dimensions")? as usize;
        if !k.is_multiple_of(GROUP) {
            return Err(format!("{name} has {k} columns, not a multiple of {GROUP}"));
        }
        let row_bytes = k / GROUP * format.block_bytes();
        let (first, n) = expert_rows(name, info, expert)?;
        let start = self.gguf.absolute_offset(info) as usize + first * row_bytes;
        let bytes = self
            .map
            .as_bytes()
            .get(start..start + n * row_bytes)
            .ok_or_else(|| format!("{name} lies outside the model file"))?;
        Ok(Matrix { format, n, k, bytes })
    }
}

pub(super) fn ov_error(e: leleka_openvino::Error) -> String {
    e.to_string()
}

impl Runtime {
    pub(super) fn make_slot(&self, key: Key) -> Result<Slot, String> {
        let (k, n, bucket) = key;
        let g = k / GROUP;
        let mut request = self.graphs[&key].request().map_err(ov_error)?;
        let x = Tensor::new(&self.ov, Element::F16, &[bucket as i64, k as i64]).map_err(ov_error)?;
        let w = Tensor::new(&self.ov, Element::I8, &[n as i64, g as i64, GROUP as i64]).map_err(ov_error)?;
        let s = Tensor::new(&self.ov, Element::F16, &[n as i64, g as i64, 1]).map_err(ov_error)?;
        request.set_input(0, &x).map_err(ov_error)?;
        request.set_input(1, &w).map_err(ov_error)?;
        request.set_input(2, &s).map_err(ov_error)?;
        Ok(Slot {
            request,
            x,
            w,
            s,
            loaded: None,
            shifts: Vec::new(),
        })
    }

    /// The index of the slot pair for a shape, compiling the graph on first use.
    pub(super) fn pair(&mut self, key: Key) -> Result<usize, String> {
        if let Some(i) = self.index.get(&key) {
            return Ok(*i);
        }
        if !self.graphs.contains_key(&key) {
            let (xml, bin) = graph::matmul_ir(key.2, key.0, key.1);
            let compiled = self.core.compile(&self.device, &xml, &bin).map_err(ov_error)?;
            self.graphs.insert(key, compiled);
        }
        let pair = Pair {
            slots: [self.make_slot(key)?, self.make_slot(key)?],
            next: 0,
        };
        self.pairs.push(pair);
        self.index.insert(key, self.pairs.len() - 1);
        Ok(self.pairs.len() - 1)
    }
}

/// Two distinct elements of a slice, mutably.
pub(super) fn two_mut<T>(items: &mut [T], i: usize, j: usize) -> (&mut T, &mut T) {
    assert_ne!(i, j);
    if i < j {
        let (a, b) = items.split_at_mut(j);
        (&mut a[i], &mut b[0])
    } else {
        let (a, b) = items.split_at_mut(i);
        (&mut b[0], &mut a[j])
    }
}

/// Expand `matrix` into the slot's weight and scale tensors and record what it holds.
pub(super) fn load(slot: &mut Slot, matrix: &Matrix<'_>, id: (String, Option<usize>)) -> Result<(), String> {
    expand::expand_parallel(
        matrix.format,
        matrix.bytes,
        slot.w.bytes_mut().map_err(ov_error)?,
        slot.s.bytes_mut().map_err(ov_error)?,
    );
    slot.shifts = expand::normalize_scales(slot.s.bytes_mut().map_err(ov_error)?, matrix.n);
    if slot.shifts.iter().all(|s| *s == 0) {
        slot.shifts.clear();
    }
    slot.loaded = Some(id);
    Ok(())
}

pub(super) fn io_error(what: &str, e: impl std::fmt::Display) -> String {
    format!("{what}: {e}")
}

pub(super) fn plan<'a>(weights: &'a Weights, p: &Product) -> Result<Plan<'a>, String> {
    if p.rows == 0 {
        return Err("a product needs at least one row".into());
    }
    let bucket = Engine::bucket_for(p.rows).ok_or_else(|| {
        format!(
            "{} rows exceed the largest bucket {}",
            p.rows,
            BUCKETS[BUCKETS.len() - 1]
        )
    })?;
    let matrix = weights.matrix(&p.name, p.expert)?;
    let key = (matrix.k, matrix.n, bucket);
    Ok(Plan {
        bucket,
        matrix,
        key,
        id: (p.name.clone(), p.expert),
    })
}

/// The first row and the row count of the matrix a tensor (or one expert of a stacked tensor) holds.
fn expert_rows(name: &str, info: &leleka_gguf::TensorInfo, expert: Option<usize>) -> Result<(usize, usize), String> {
    let total_rows = info.dims[1..].iter().product::<u64>() as usize;
    match expert {
        None => Ok((0, total_rows)),
        Some(e) => {
            if info.dims.len() != 3 || e >= info.dims[2] as usize {
                return Err(format!("{name} has no expert {e}"));
            }
            let per = info.dims[1] as usize;
            Ok((e * per, per))
        }
    }
}
