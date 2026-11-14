//! Same actual sealed rows and transaction, native first, no publication.
use super::{
    ChunkFfnLayer, ChunkFfnRow, Error, ExpertReady, K, LayerId, ModelBinding, MoeExpertStage, MoeWeightCache,
    QwenChunkTxn, Result,
};
use crate::qwen_forward::layer0_mmq_observation as observation;
fn counters(cache: &MoeWeightCache<'_>) -> [u64; 5] {
    let c = cache.counters();
    [c.hits, c.misses, c.read_bytes, c.upload_bytes, c.eviction_bytes]
}
fn validate_source_row(
    binding: &ModelBinding,
    layer: LayerId,
    chunk: &QwenChunkTxn<'_, '_>,
    (index, row): (usize, &ChunkFfnRow),
    initial: bool,
) -> Result<()> {
    chunk.validate_ffn_row(index, layer, row)?;
    let (token, position) = chunk.row_ids(index)?;
    if position.get() != index as u64 {
        return Err(Error::IdentityMismatch);
    }
    row.row().validate(&binding.identity(), token, position, layer)?;
    let ids: [u32; K] = std::array::from_fn(|slot| row.row().route.experts()[slot].get());
    let weights: [f32; K] = std::array::from_fn(|slot| row.row().route.weights()[slot].get());
    if initial {
        observation::input(index, row.row().read.ready().mixed(), &ids, &weights)
    } else {
        observation::validate_input(index, row.row().read.ready().mixed(), &ids, &weights)
    }
}
fn validate_sources(
    binding: &ModelBinding,
    layer: LayerId,
    rows: &[ChunkFfnRow],
    chunk: &QwenChunkTxn<'_, '_>,
    initial: bool,
) -> Result<()> {
    if layer.get() != 0 || rows.len() != 4 || chunk.len() != 4 {
        return Err(Error::IdentityMismatch);
    }
    for (index, row) in rows.iter().enumerate() {
        validate_source_row(binding, layer, chunk, (index, row), initial)?;
    }
    Ok(())
}
fn check_products(binding: &ModelBinding, rows: &[ChunkFfnRow], products: &[ExpertReady]) -> Result<()> {
    if products.len() != rows.len() {
        return Err(Error::IdentityMismatch);
    }
    for (index, (product, row)) in products.iter().zip(rows).enumerate() {
        product.validate_origin(&binding.identity())?;
        if product.identity() != row.row().route.identity() {
            return Err(Error::IdentityMismatch);
        }
        observation::final_values(index, product.output())?;
    }
    Ok(())
}
fn witness_delta(before: (u64, u64, u64), after: (u64, u64, u64)) -> Result<[u64; 3]> {
    Ok([
        after.0.checked_sub(before.0).ok_or(Error::Overflow)?,
        after.1.checked_sub(before.1).ok_or(Error::Overflow)?,
        after.2.checked_sub(before.2).ok_or(Error::Overflow)?,
    ])
}
/// The layer-0 FFN rows of a chunk with the binding and layer they belong to.
#[derive(Clone, Copy)]
struct Layer0Rows<'a> {
    binding: &'a ModelBinding,
    layer: LayerId,
    rows: &'a [ChunkFfnRow],
}
impl MoeExpertStage {
    fn test_layer0_arm<'ctx>(
        layer0: Layer0Rows<'_>,
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
        arm: usize,
    ) -> Result<()> {
        let Layer0Rows { binding, layer, rows } = layer0;
        let _arm = observation::arm(arm)?;
        let products = if arm == 0 {
            Self::execute_chunk(ChunkFfnLayer { binding, layer, rows }, chunk, cache, &mut || false)?
        } else {
            Self::execute_chunk_mmq(ChunkFfnLayer { binding, layer, rows }, chunk, cache, &mut || false)?
        };
        check_products(binding, rows, &products)?;
        validate_sources(binding, layer, rows, chunk, false)?;
        observation::cache(arm + 1, counters(cache))?;
        drop(products);
        Ok(())
    }
    pub(in crate::qwen_forward) fn test_layer0_same_rows<'ctx>(
        binding: &ModelBinding,
        layer: LayerId,
        rows: &[ChunkFfnRow],
        chunk: &mut QwenChunkTxn<'_, 'ctx>,
        cache: &mut MoeWeightCache<'ctx>,
    ) -> Result<()> {
        validate_sources(binding, layer, rows, chunk, true)?;
        observation::cache(0, counters(cache))?;
        let before = cache.test_mmq_dispatch_witness();
        for arm in 0..2 {
            Self::test_layer0_arm(Layer0Rows { binding, layer, rows }, chunk, cache, arm)?;
        }
        observation::complete(witness_delta(before, cache.test_mmq_dispatch_witness())?)
    }
}
