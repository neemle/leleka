//! Per-part sampling of the original GGUF payload against the KAR reconstruction.

use super::{
    File, RecordError, SampleWindow, VerifiedRangeDecoder, gguf, gguf_f32_stream, kar_shard_plan, sample_windows,
};

/// Open source shard and archive decoder used while sampling the parts of one shard.
pub(super) struct Sampler<'a> {
    pub(super) source: &'a mut File,
    pub(super) decoder: &'a mut VerifiedRangeDecoder,
    pub(super) levels: u8,
}

#[derive(Default)]
struct Sums {
    error: f64,
    reference: f64,
    sampled: u64,
}

impl Sums {
    fn add(&mut self, original: &[f32], reconstructed: &[f32], window_elements: u64) {
        for (expected, actual) in original.iter().zip(reconstructed) {
            let delta = f64::from(*expected) - f64::from(*actual);
            self.error += delta * delta;
            self.reference += f64::from(*expected).powi(2);
        }
        self.sampled += window_elements;
    }

    fn relative_l2(&self) -> f64 {
        if self.reference == 0.0 {
            self.error.sqrt()
        } else {
            (self.error / self.reference).sqrt()
        }
    }
}

fn window_offset(
    tensor_start: Option<u64>,
    part: &kar_shard_plan::PartIdentity,
    window: &SampleWindow,
    block: (u64, u64),
) -> Result<u64, String> {
    Ok(tensor_start
        .and_then(|offset| offset.checked_add(part.source_byte_offset))
        .and_then(|offset| offset.checked_add(window.start / block.0 * block.1))
        .ok_or("GGUF sample offset overflow")?)
}

impl Sampler<'_> {
    fn original(
        &mut self,
        part: &kar_shard_plan::PartIdentity,
        window: &SampleWindow,
        absolute: u64,
        source_bytes: u64,
    ) -> Result<Vec<f32>, String> {
        let mut original = Vec::with_capacity(window.elements as usize);
        let decoded_bytes = gguf_f32_stream::visit(
            self.source,
            absolute,
            part.source_kind,
            source_bytes,
            |_, f32_bytes| {
                original.extend(
                    f32_bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| f32::from_le_bytes(*word)),
                );
                Ok(())
            },
        )?;
        if decoded_bytes != window.elements * 4 || original.len() != window.elements as usize {
            return Err(format!("{}: GGUF sample shape changed", part.name));
        }
        Ok(original)
    }

    fn reconstructed(
        &mut self,
        part: &kar_shard_plan::PartIdentity,
        window: &SampleWindow,
        expected_len: usize,
    ) -> Result<Vec<f32>, String> {
        let reconstructed = self.decoder.decode_range(
            &part.name,
            self.levels,
            window.start as usize,
            window.elements as usize,
        )?;
        if reconstructed.len() != expected_len {
            return Err(format!("{}: KAR sample shape changed", part.name));
        }
        Ok(reconstructed)
    }

    fn window(
        &mut self,
        tensor_start: Option<u64>,
        part: &kar_shard_plan::PartIdentity,
        window: &SampleWindow,
        block: (u64, u64),
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let absolute = window_offset(tensor_start, part, window, block)?;
        let source_bytes = window.elements / block.0 * block.1;
        let original = self.original(part, window, absolute, source_bytes)?;
        let reconstructed = self.reconstructed(part, window, original.len())?;
        Ok((original, reconstructed))
    }

    /// Samples the parts of every tensor of one shard; `parts` starts at the shard's first tensor.
    pub(super) fn shard(
        &mut self,
        index: &gguf::TensorIndex,
        parts: &[Vec<kar_shard_plan::PartIdentity>],
        records: &mut Vec<RecordError>,
    ) -> Result<(), String> {
        for (number, tensor) in index.tensors.iter().enumerate() {
            let group = parts.get(number).ok_or("KAR source part count changed")?;
            let tensor_start = index.summary.data_start.checked_add(tensor.offset);
            for part in group {
                records.push(self.record(tensor_start, part)?);
            }
        }
        Ok(())
    }

    /// Samples every window of one part and returns its distortion record.
    pub(super) fn record(
        &mut self,
        tensor_start: Option<u64>,
        part: &kar_shard_plan::PartIdentity,
    ) -> Result<RecordError, String> {
        let block = gguf::block_geometry(part.source_kind).ok_or("unsupported GGUF source kind")?;
        let elements = part.derived_bytes / 4;
        let windows = sample_windows(elements, block.0)?;
        let mut sums = Sums::default();
        for window in &windows {
            let (original, reconstructed) = self.window(tensor_start, part, window, block)?;
            sums.add(&original, &reconstructed, window.elements);
        }
        let relative_l2 = sums.relative_l2();
        if !relative_l2.is_finite() {
            return Err(format!("{}: non-finite KAR sample error", part.name));
        }
        Ok(RecordError {
            name: part.name.clone(),
            parent_name: part.parent_name.clone(),
            source_kind: part.source_kind,
            elements,
            sampled_elements: sums.sampled,
            relative_l2,
            windows,
        })
    }
}
