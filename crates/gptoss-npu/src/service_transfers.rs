//! Fetching and putting data in the shared regions and the service matrix product.

use super::{
    Client, Dispatch, Instant, ModelError, NpuPrefill, ProductRegions, Region, ServiceTensor, fail, half, halves_of,
    par, scale_columns,
};

impl NpuPrefill {
    /// `rows` half floats from `region` as floats.
    pub(super) fn fetch(&self, region: Region, rows: usize, width: usize) -> Result<Vec<f32>, ModelError> {
        let halves = self.client.get(region, rows * width).map_err(fail)?;
        let dispatch = self.dispatch;
        let mut out = vec![0.0f32; rows * width];
        par::for_chunks(&mut out, width * 16, |i, chunk| {
            let start = i * width * 16;
            dispatch
                .f16_to_f32(&halves[start..start + chunk.len()], chunk)
                .expect("equal lengths");
        });
        if let Some(shifts) = self.shifts.get(&region.offset) {
            scale_columns(&mut out, width, shifts);
        }
        Ok(out)
    }

    pub(super) fn put_floats(&self, dispatch: &Dispatch, region: Region, values: &[f32]) -> Result<(), ModelError> {
        let halves = halves_of(dispatch, values, self.quantize_activations);
        self.client.put(region, &halves).map_err(fail)
    }

    pub(super) fn product(
        &mut self,
        tensor: ServiceTensor,
        rows: usize,
        (k, n): (usize, usize),
        io: ProductRegions,
    ) -> Result<(), ModelError> {
        let ProductRegions { input, out } = io;
        // Measurement timer, not decision logic (instant-now exception in architecture.json).
        let started = Instant::now();
        let shifts = self.client.product(tensor, rows, n, io).map_err(fail)?;
        match shifts {
            Some(s) => {
                self.shifts.insert(out.offset, s);
            }
            None => {
                self.shifts.remove(&out.offset);
            }
        }
        self.timings.npu += started.elapsed();
        if let Some(mut shadow) = self.shadow.take() {
            let ServiceTensor { name, expert } = tensor;
            self.compare_with_shadow(&mut shadow, (name, expert), (rows, k, n), (input, out))?;
            self.shadow = Some(shadow);
        }
        Ok(())
    }

    /// Debugging aid: the same product on a second device, compared with ours.
    fn compare_with_shadow(
        &mut self,
        shadow: &mut Client,
        (name, expert): (&str, Option<usize>),
        (rows, k, n): (usize, usize, usize),
        (input, out): (Region, Region),
    ) -> Result<(), ModelError> {
        let x = self.client.get(input, rows * k).map_err(fail)?;
        let ours = self.fetch(out, rows, n)?;
        let sl = shadow.layout;
        shadow.put(sl.input_a, &x).map_err(fail)?;
        let io = ProductRegions { input: sl.input_a, out: sl.out[0] };
        let their_shifts = shadow.product(ServiceTensor { name, expert }, rows, n, io).map_err(fail)?;
        let halves = shadow.get(sl.out[0], rows * n).map_err(fail)?;
        let mut theirs = vec![0.0f32; rows * n];
        half::to_f32(&halves, &mut theirs);
        if let Some(s) = their_shifts {
            scale_columns(&mut theirs, n, &s);
        }
        let (rel, bad) = relative_difference(&ours, &theirs);
        let worst_in = largest_magnitude(&x);
        if rel > 5e-3 || bad > 0 {
            eprintln!(
                "shadow: {name} expert {expert:?} rows {rows}: relative rms {rel:.2e}, \
                 {bad} non-finite, max |input| {worst_in:.1}"
            );
        }
        Ok(())
    }
}

/// The relative rms difference of two results and how many of ours are not finite.
fn relative_difference(ours: &[f32], theirs: &[f32]) -> (f64, usize) {
    let (mut num, mut den, mut bad) = (0f64, 0f64, 0usize);
    for (a, b) in ours.iter().zip(theirs) {
        bad += usize::from(!a.is_finite());
        let d = f64::from(*a) - f64::from(*b);
        num += d * d;
        den += f64::from(*b) * f64::from(*b);
    }
    ((num / den.max(1e-30)).sqrt(), bad)
}

/// The largest absolute value among half precision `bits`.
fn largest_magnitude(bits: &[u16]) -> f32 {
    let mut values = vec![0.0f32; bits.len()];
    half::to_f32(bits, &mut values);
    values.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}
