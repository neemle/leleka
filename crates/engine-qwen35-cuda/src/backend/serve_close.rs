//! The end of a loaded native model: the weights and the context are closed and the Unload caller is answered.
use super::*;
use leleka_cuda_driver::Context;

/// What closing the weights left to settle with the context.
pub(super) struct Closed {
    caches_failed: bool,
    unload_reply: Option<Reply<()>>,
}

/// Mark the model not ready, drop the conversations, report the cache counters and close the caches.
pub(super) fn close_weights(
    shared: &Shared,
    mut conversations: Conversations<'_>,
    weights: Weights<'_, '_>,
    unload_reply: Option<Reply<()>>,
) -> Closed {
    shared.ready.store(false, Ordering::Release);
    conversations.clear();
    drop(conversations);
    log_final_counters(&weights);
    let Weights {
        dense_cache,
        moe_cache,
        kar_cache,
        output,
        ..
    } = weights;
    let moe_closed = moe_cache.close();
    let dense_closed = dense_cache.close();
    drop(kar_cache);
    drop(output);
    Closed {
        caches_failed: moe_closed.is_err() || dense_closed.is_err(),
        unload_reply,
    }
}

fn log_final_counters(weights: &Weights<'_, '_>) {
    use std::io::Write;
    let moe = weights.moe_cache.counters();
    let dense = weights.dense_cache.counters();
    let _ = writeln!(
        std::io::stderr().lock(),
        "leleka-weight-cache hits={} misses={} read_bytes={} upload_bytes={} eviction_bytes={} \
         dense_hits={} dense_matrices={} dense_read_bytes={} dense_upload_bytes={}",
        moe.hits,
        moe.misses,
        moe.read_bytes,
        moe.upload_bytes,
        moe.eviction_bytes,
        dense.hits,
        dense.matrices,
        dense.read_bytes,
        dense.upload_bytes
    );
}

/// Close the context once nothing borrows it, mark the owner shut down on a failure and answer Unload.
pub(super) fn close_context(
    shared: &Shared,
    context: Rc<Context<'_>>,
    closed: Closed,
) -> Result<(), BackendError> {
    let context_closed = Rc::try_unwrap(context)
        .map_err(|_| unavailable("native context still borrowed"))?
        .close()
        .map_err(|_| unavailable("native context cleanup failed"));
    let result = context_closed.and_then(|()| {
        if closed.caches_failed {
            Err(unavailable("weight cache cleanup failed"))
        } else {
            Ok(())
        }
    });
    if result.is_err() {
        shared.shutdown.store(true, Ordering::Release);
    }
    if let Some(reply) = closed.unload_reply {
        let _ = reply.send(result);
    }
    Ok(())
}
