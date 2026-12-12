//! Where a load without a KAR archive may take its PLE rows from.

use crate::settings::Settings;
use leleka_cuda_driver::{Catalog, KernelSet};

/// Whether a Load without a KAR archive takes its PLE rows from the GGUF shard: always for a model whose shipped
/// profiles pin no KAR form of its n-gram table, since there is nothing else to read them from; for a model that has
/// one, only on the experimental `LELEKA_ORIGINAL_SERVE_GGUF_PLE=1`.
pub(crate) fn gguf_ple_admitted(settings: &Settings, kernel_set: &KernelSet) -> bool {
    settings.serve.gguf_ple || !Catalog::shipped().pins_kar_ngram_table(kernel_set.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::MapEnv;
    use leleka_cuda_driver::{FLASH_NEXT, QWEN4_35B};

    #[test]
    fn a_model_with_a_kar_table_takes_the_gguf_rows_only_on_request() {
        let unset = Settings::from_source(&MapEnv::new());
        let asked = Settings::from_source(&MapEnv::of(&[("LELEKA_ORIGINAL_SERVE_GGUF_PLE", "1")]));
        assert!(!gguf_ple_admitted(&unset, &FLASH_NEXT));
        assert!(gguf_ple_admitted(&asked, &FLASH_NEXT));
    }

    #[test]
    fn a_model_without_a_kar_table_takes_the_gguf_rows_by_default() {
        assert!(gguf_ple_admitted(&Settings::from_source(&MapEnv::new()), &QWEN4_35B));
    }
}
