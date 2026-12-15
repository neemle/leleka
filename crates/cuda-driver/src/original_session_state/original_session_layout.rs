//! Layout of a session state: finds the GDN point spans and the primary QSA layout and carves the arena.

use super::{OriginalLayerBounds, OriginalSessionGeometry, OriginalSessionKvPolicy, OriginalSessionLayout, Result};

mod new_phases;
use new_phases::Request;

impl OriginalSessionLayout {
    pub(crate) fn new(
        g: OriginalSessionGeometry,
        cells: usize,
        k: usize,
        layers: OriginalLayerBounds,
        p: OriginalSessionKvPolicy,
    ) -> Result<Self> {
        let r = Request { g, cells, k, bounds: (layers.lo, layers.hi), p };
        r.check()?;
        let layers = r.layer_range()?;
        let split = r.split(layers)?;
        let sizes = r.sizes(&split)?;
        let carved = r.carve(&split, &sizes)?;
        r.assemble((layers, &split, &sizes), carved)
    }
}
