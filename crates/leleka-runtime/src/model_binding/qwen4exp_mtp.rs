//! Private fixed Qwen MTP pack binding; no draft execution or readiness from metadata.
//! Provenance: raw manifest 1ad281ed87ad9cd42f9c048e9c49172165ea714a600d15f1d80cd0a02db12328,
//! checkpoint de4b8e4d43b917e7706784d8bb445c9af86a3540; offline mtp_rt.py
//! 2d128e3a62f8f4810e1837cf4292d0e8473c80c384c2f2e10e2c9bfc4e94a531.
//! Converted norms contain 1+w already. Optional draft vocabulary remains unused.
#![allow(dead_code)]
use super::{BindingIdentity, InputBindingError, InputResult, ModelBinding};
use std::{fs::File, path::Path};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpKind {
    Q8_0,
    Bf16,
    F32,
    Q2_0,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpExpertMatrix {
    Gate,
    Up,
    Down,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpRole {
    FcEmbedding,
    FcHidden,
    FinalNorm,
    FinalDown,
    FinalUp,
    AttentionInject,
    AttentionNorm,
    AttentionDown,
    AttentionUp,
    ExpertDown,
    ExpertGateUp,
    Router,
    SharedDown,
    SharedGate,
    SharedUp,
    SharedScalar,
    FfnInject,
    FfnNorm,
    FfnDown,
    FfnUp,
    IndexProjection,
    IndexKeyNorm,
    IndexQueryNorm,
    KeyNorm,
    KeyProjection,
    AttentionOutput,
    QueryNorm,
    QueryProjection,
    ValueProjection,
    EmbeddingNorm,
    HiddenNorm,
}
#[derive(Clone, Copy)]
struct Descriptor {
    role: MtpRole,
    name: &'static str,
    source_name: &'static str,
    source_file: &'static str,
    source_shape: &'static [u64],
    source_bytes: u64,
    source_sha256: &'static str,
    dense: Option<Dense>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Dense {
    kind: MtpKind,
    rows: usize,
    columns: usize,
    offset: u64,
    bytes: u64,
}
const DESCRIPTORS: [Descriptor; 31] = [
    Descriptor {
        role: MtpRole::FcEmbedding,
        name: "fc_embedding.weight",
        source_name: "mtp.fc_embedding.weight",
        source_file: "tensors/mtp.fc_embedding.weight.bin",
        source_shape: &[2560, 2560],
        source_bytes: 13107200,
        source_sha256: "241d6e87ded317a61b1aeb3ca4e28c53f1caba09ad5be66092e91fe5e3e14751",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 2560,
            columns: 2560,
            offset: 0,
            bytes: 6963200,
        }),
    },
    Descriptor {
        role: MtpRole::FcHidden,
        name: "fc_hidden.weight",
        source_name: "mtp.fc_hidden.weight",
        source_file: "tensors/mtp.fc_hidden.weight.bin",
        source_shape: &[2560, 2560],
        source_bytes: 13107200,
        source_sha256: "97c8e427ad0177e2c713ed24a397d815b523eda15ef453f1ae6463f6c70a8f96",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 2560,
            columns: 2560,
            offset: 6963200,
            bytes: 6963200,
        }),
    },
    Descriptor {
        role: MtpRole::FinalNorm,
        name: "hyper_connection_mixer.hc_norm.weight",
        source_name: "mtp.hyper_connection_mixer.hc_norm.weight",
        source_file: "tensors/mtp.hyper_connection_mixer.hc_norm.weight.bin",
        source_shape: &[10240],
        source_bytes: 20480,
        source_sha256: "ce948a398e15aeaa403c424cda34e6eed296ab2570d591bb5ff3da642b255d64",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 10240,
            offset: 13926400,
            bytes: 40960,
        }),
    },
    Descriptor {
        role: MtpRole::FinalDown,
        name: "hyper_connection_mixer.input_mix_weight_down.weight",
        source_name: "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        source_file: "tensors/mtp.hyper_connection_mixer.input_mix_weight_down.weight.bin",
        source_shape: &[320, 10240],
        source_bytes: 6553600,
        source_sha256: "c633d2841fda463e82045e0b93fb8cb8d511ec0c9eda616020f01aca18d71947",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 320,
            columns: 10240,
            offset: 13967360,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::FinalUp,
        name: "hyper_connection_mixer.input_mix_weight_up.weight",
        source_name: "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        source_file: "tensors/mtp.hyper_connection_mixer.input_mix_weight_up.weight.bin",
        source_shape: &[10240, 320],
        source_bytes: 6553600,
        source_sha256: "6565285f0ba2923703252763cfc11d8a9bda40ab42e7548e12464b04dbdbec13",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 10240,
            columns: 320,
            offset: 20520960,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::AttentionInject,
        name: "attn_hyper_connection.block_inject_weight.weight",
        source_name: "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        source_file: "tensors/mtp.layers.0.attn_hyper_connection.block_inject_weight.weight.bin",
        source_shape: &[4, 10240],
        source_bytes: 81920,
        source_sha256: "c8afff64e7f54412d02120097c4255033c55245e1c1eed84cc630d428ccb864c",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 4,
            columns: 10240,
            offset: 27074560,
            bytes: 81920,
        }),
    },
    Descriptor {
        role: MtpRole::AttentionNorm,
        name: "attn_hyper_connection.hc_norm.weight",
        source_name: "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        source_file: "tensors/mtp.layers.0.attn_hyper_connection.hc_norm.weight.bin",
        source_shape: &[10240],
        source_bytes: 20480,
        source_sha256: "1fb619aeaaf637ccd70f46f1f8f8116e6a46448cb43026b246de8ee8286ed809",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 10240,
            offset: 27156480,
            bytes: 40960,
        }),
    },
    Descriptor {
        role: MtpRole::AttentionDown,
        name: "attn_hyper_connection.input_mix_weight_down.weight",
        source_name: "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        source_file: "tensors/mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight.bin",
        source_shape: &[320, 10240],
        source_bytes: 6553600,
        source_sha256: "e80ac8bf3e270e9d5a949ec7c913329dc8de017d69851334820fae7b8c86a7f5",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 320,
            columns: 10240,
            offset: 27197440,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::AttentionUp,
        name: "attn_hyper_connection.input_mix_weight_up.weight",
        source_name: "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        source_file: "tensors/mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight.bin",
        source_shape: &[10240, 320],
        source_bytes: 6553600,
        source_sha256: "f80f1fd44e1183e7764ea496b11ff89ead9dd758f861d4e79a770bf54956b1a5",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 10240,
            columns: 320,
            offset: 33751040,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::ExpertDown,
        name: "mlp.experts.down_proj",
        source_name: "mtp.layers.0.mlp.experts.down_proj",
        source_file: "tensors/mtp.layers.0.mlp.experts.down_proj.bin",
        source_shape: &[512, 2560, 640],
        source_bytes: 1677721600,
        source_sha256: "539c46234f73bac70450f731f40e715f77ac32faf77def0f3f800e58aaabbbc0",
        dense: None,
    },
    Descriptor {
        role: MtpRole::ExpertGateUp,
        name: "mlp.experts.gate_up_proj",
        source_name: "mtp.layers.0.mlp.experts.gate_up_proj",
        source_file: "tensors/mtp.layers.0.mlp.experts.gate_up_proj.bin",
        source_shape: &[512, 1280, 2560],
        source_bytes: 3355443200,
        source_sha256: "839e98f9642ebc884b178abd2090b6dc8b0bcd81ed92d7f7a08314c6a68f96d5",
        dense: None,
    },
    Descriptor {
        role: MtpRole::Router,
        name: "mlp.gate.weight",
        source_name: "mtp.layers.0.mlp.gate.weight",
        source_file: "tensors/mtp.layers.0.mlp.gate.weight.bin",
        source_shape: &[512, 2560],
        source_bytes: 2621440,
        source_sha256: "f0d35fa41b360a08bc0c5b1e5766aa42df960291716ee189208b5d2599462c20",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 512,
            columns: 2560,
            offset: 40304640,
            bytes: 2621440,
        }),
    },
    Descriptor {
        role: MtpRole::SharedDown,
        name: "mlp.shared_expert.down_proj.weight",
        source_name: "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        source_file: "tensors/mtp.layers.0.mlp.shared_expert.down_proj.weight.bin",
        source_shape: &[2560, 640],
        source_bytes: 3276800,
        source_sha256: "d2ced8c81367cc494599d1a8cdc279c3dd6579b628ded05acd7495e99cee01d8",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 2560,
            columns: 640,
            offset: 42926080,
            bytes: 1740800,
        }),
    },
    Descriptor {
        role: MtpRole::SharedGate,
        name: "mlp.shared_expert.gate_proj.weight",
        source_name: "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        source_file: "tensors/mtp.layers.0.mlp.shared_expert.gate_proj.weight.bin",
        source_shape: &[640, 2560],
        source_bytes: 3276800,
        source_sha256: "f4a81109165853b3b64f36d809f98094b599763364070f5fa079200e1c386d4c",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 640,
            columns: 2560,
            offset: 44666880,
            bytes: 1740800,
        }),
    },
    Descriptor {
        role: MtpRole::SharedUp,
        name: "mlp.shared_expert.up_proj.weight",
        source_name: "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        source_file: "tensors/mtp.layers.0.mlp.shared_expert.up_proj.weight.bin",
        source_shape: &[640, 2560],
        source_bytes: 3276800,
        source_sha256: "172586861eea53efbff10afc43ded5b6e49c83879e9efc01e089c652bbb0a156",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 640,
            columns: 2560,
            offset: 46407680,
            bytes: 1740800,
        }),
    },
    Descriptor {
        role: MtpRole::SharedScalar,
        name: "mlp.shared_expert_gate.weight",
        source_name: "mtp.layers.0.mlp.shared_expert_gate.weight",
        source_file: "tensors/mtp.layers.0.mlp.shared_expert_gate.weight.bin",
        source_shape: &[1, 2560],
        source_bytes: 5120,
        source_sha256: "acdd306d9996d356e4667a16ff63af6fef086fc7f570f1bc00bbe882a2a93f6e",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 1,
            columns: 2560,
            offset: 48148480,
            bytes: 5120,
        }),
    },
    Descriptor {
        role: MtpRole::FfnInject,
        name: "mlp_hyper_connection.block_inject_weight.weight",
        source_name: "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        source_file: "tensors/mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight.bin",
        source_shape: &[4, 10240],
        source_bytes: 81920,
        source_sha256: "c5782dd92b479a1f8ef43d683fe9c917fd9e8fba81f23c1aae8817bfe4b476a6",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 4,
            columns: 10240,
            offset: 48153600,
            bytes: 81920,
        }),
    },
    Descriptor {
        role: MtpRole::FfnNorm,
        name: "mlp_hyper_connection.hc_norm.weight",
        source_name: "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        source_file: "tensors/mtp.layers.0.mlp_hyper_connection.hc_norm.weight.bin",
        source_shape: &[10240],
        source_bytes: 20480,
        source_sha256: "21a504876b5e7b788301557c68dfb757999430eba36c66ec8ab96a63604dbfd1",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 10240,
            offset: 48235520,
            bytes: 40960,
        }),
    },
    Descriptor {
        role: MtpRole::FfnDown,
        name: "mlp_hyper_connection.input_mix_weight_down.weight",
        source_name: "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        source_file: "tensors/mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight.bin",
        source_shape: &[320, 10240],
        source_bytes: 6553600,
        source_sha256: "b71240036dea954e034d5ae04e097bcd7ac51cb28a44e4c93d198af3447278a1",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 320,
            columns: 10240,
            offset: 48276480,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::FfnUp,
        name: "mlp_hyper_connection.input_mix_weight_up.weight",
        source_name: "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        source_file: "tensors/mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight.bin",
        source_shape: &[10240, 320],
        source_bytes: 6553600,
        source_sha256: "40756866bf2a5e82c28e407f717b6fa07614d593f78e79c7ceb2cd4ffe6dda94",
        dense: Some(Dense {
            kind: MtpKind::Bf16,
            rows: 10240,
            columns: 320,
            offset: 54830080,
            bytes: 6553600,
        }),
    },
    Descriptor {
        role: MtpRole::IndexProjection,
        name: "self_attn.indexer.index_qk_proj.weight",
        source_name: "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        source_file: "tensors/mtp.layers.0.self_attn.indexer.index_qk_proj.weight.bin",
        source_shape: &[640, 2560],
        source_bytes: 3276800,
        source_sha256: "2befafae6e944c1fc651fd73d4d527eb6f138a6c1679065b003128ee3150e859",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 640,
            columns: 2560,
            offset: 61383680,
            bytes: 1740800,
        }),
    },
    Descriptor {
        role: MtpRole::IndexKeyNorm,
        name: "self_attn.indexer.k_layernorm.weight",
        source_name: "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        source_file: "tensors/mtp.layers.0.self_attn.indexer.k_layernorm.weight.bin",
        source_shape: &[128],
        source_bytes: 256,
        source_sha256: "2db621f6a08b4085756fc69d60a4a1bd1d7fbf5d406456d2477075842efaae54",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 128,
            offset: 63124480,
            bytes: 512,
        }),
    },
    Descriptor {
        role: MtpRole::IndexQueryNorm,
        name: "self_attn.indexer.q_layernorm.weight",
        source_name: "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        source_file: "tensors/mtp.layers.0.self_attn.indexer.q_layernorm.weight.bin",
        source_shape: &[128],
        source_bytes: 256,
        source_sha256: "afaf59f68e251939970ffdeacad0667dffc657a522bea62cdc44a52816fc49d6",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 128,
            offset: 63124992,
            bytes: 512,
        }),
    },
    Descriptor {
        role: MtpRole::KeyNorm,
        name: "self_attn.k_norm.weight",
        source_name: "mtp.layers.0.self_attn.k_norm.weight",
        source_file: "tensors/mtp.layers.0.self_attn.k_norm.weight.bin",
        source_shape: &[256],
        source_bytes: 512,
        source_sha256: "8f924b0357cf936e14fc34518205d000e1423aa60626827df81b0804fae8cdfd",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 256,
            offset: 63125504,
            bytes: 1024,
        }),
    },
    Descriptor {
        role: MtpRole::KeyProjection,
        name: "self_attn.k_proj.weight",
        source_name: "mtp.layers.0.self_attn.k_proj.weight",
        source_file: "tensors/mtp.layers.0.self_attn.k_proj.weight.bin",
        source_shape: &[512, 2560],
        source_bytes: 2621440,
        source_sha256: "1a295dc2d6e633e808aeb19e00c97856a1817bbfcc83f5b610e2bfcacfcb8c38",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 512,
            columns: 2560,
            offset: 63126528,
            bytes: 1392640,
        }),
    },
    Descriptor {
        role: MtpRole::AttentionOutput,
        name: "self_attn.o_proj.weight",
        source_name: "mtp.layers.0.self_attn.o_proj.weight",
        source_file: "tensors/mtp.layers.0.self_attn.o_proj.weight.bin",
        source_shape: &[2560, 6144],
        source_bytes: 31457280,
        source_sha256: "9d2fcf0ac6ac19de87f638f710cfd1af6ad14141e75b7d3d5d29fbd06f374219",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 2560,
            columns: 6144,
            offset: 64519168,
            bytes: 16711680,
        }),
    },
    Descriptor {
        role: MtpRole::QueryNorm,
        name: "self_attn.q_norm.weight",
        source_name: "mtp.layers.0.self_attn.q_norm.weight",
        source_file: "tensors/mtp.layers.0.self_attn.q_norm.weight.bin",
        source_shape: &[256],
        source_bytes: 512,
        source_sha256: "57957aa1e7c5a3ac628bff0ec5522ad55a39b8c0b8bd2d324ae640e3771617ef",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 256,
            offset: 81230848,
            bytes: 1024,
        }),
    },
    Descriptor {
        role: MtpRole::QueryProjection,
        name: "self_attn.q_proj.weight",
        source_name: "mtp.layers.0.self_attn.q_proj.weight",
        source_file: "tensors/mtp.layers.0.self_attn.q_proj.weight.bin",
        source_shape: &[12288, 2560],
        source_bytes: 62914560,
        source_sha256: "5220aef3d288f40759f7356af9ef453e5ac0256a38749a9bb803a4e9db58150d",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 12288,
            columns: 2560,
            offset: 81231872,
            bytes: 33423360,
        }),
    },
    Descriptor {
        role: MtpRole::ValueProjection,
        name: "self_attn.v_proj.weight",
        source_name: "mtp.layers.0.self_attn.v_proj.weight",
        source_file: "tensors/mtp.layers.0.self_attn.v_proj.weight.bin",
        source_shape: &[512, 2560],
        source_bytes: 2621440,
        source_sha256: "39cb12f5424e965fa71fb81db0ee230c701b7b1e0b72c36641fde7e0e41bff41",
        dense: Some(Dense {
            kind: MtpKind::Q8_0,
            rows: 512,
            columns: 2560,
            offset: 114655232,
            bytes: 1392640,
        }),
    },
    Descriptor {
        role: MtpRole::EmbeddingNorm,
        name: "pre_fc_norm_embedding.weight",
        source_name: "mtp.pre_fc_norm_embedding.weight",
        source_file: "tensors/mtp.pre_fc_norm_embedding.weight.bin",
        source_shape: &[2560],
        source_bytes: 5120,
        source_sha256: "04c4a570850e06f2d8913da8220d54d4c7f87db6eb6d45480b938e8ba41d6a86",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 2560,
            offset: 116047872,
            bytes: 10240,
        }),
    },
    Descriptor {
        role: MtpRole::HiddenNorm,
        name: "pre_fc_norm_hidden.weight",
        source_name: "mtp.pre_fc_norm_hidden.weight",
        source_file: "tensors/mtp.pre_fc_norm_hidden.weight.bin",
        source_shape: &[10240],
        source_bytes: 20480,
        source_sha256: "b933b44559879449b1baf2af8385c5c237347307e3fd452394870cb53e6eab6d",
        dense: Some(Dense {
            kind: MtpKind::F32,
            rows: 1,
            columns: 10240,
            offset: 116058112,
            bytes: 40960,
        }),
    },
];
const DENSE_BYTES: u64 = 116_099_072;
const EXPERT_BYTES: u64 = 707_788_800;
const EXPERT_BLOB: u64 = 1_382_400;
const INDEX_BYTES: u64 = 1851;
const MAX_ROWS: usize = 64;
const MAX_READ: usize = 1_310_720;
const INDEX_LIMIT: usize = 65_536;
const FILE_PINS: [(&str, u64, &str); 3] = [
    (
        "dense.txt",
        INDEX_BYTES,
        "991456cf4eb266eb8a888c349e548d11bc640f5dbd9149439aa9786af0f732fd",
    ),
    (
        "dense.bin",
        DENSE_BYTES,
        "c724dc0b0822ada5d2977bf5bde821605feabaa64ea2e0045b67ca656329070a",
    ),
    (
        "experts.bin",
        EXPERT_BYTES,
        "09398406be61f1f54c93861f449e48b8df0bfccbc9ec9b2b7636775a6ea9244f",
    ),
];

/// Validation-only receipt. This cannot construct a verified weights owner.
struct MtpIndex;

/// Bytes remain local to the runtime; no device/raw file owner escapes.
pub(crate) struct MtpRows {
    kind: MtpKind,
    rows: usize,
    columns: usize,
    bytes: Vec<u8>,
}

pub(crate) struct MtpWeights {
    identity: BindingIdentity,
    _index: File,
    dense: File,
    experts: File,
}

/// Windows: there is no unlinked-inode copy. The pinned file is opened read-only with a sharing mode that keeps every
/// writer out for as long as the handle lives, its length is checked and its SHA-256 is verified in place; that
/// handle is the owner (the Linux form verifies a private frozen copy instead). `owner_root` is not used.
#[cfg(target_os = "windows")]
mod backing {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::os::windows::fs::{FileExt, OpenOptionsExt};
    const SCRATCH: usize = 8 * 1024 * 1024;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    pub(super) fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buffer.is_empty() {
            let count = file.seek_read(buffer, offset)?;
            if count == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            buffer = &mut buffer[count..];
            offset += count as u64;
        }
        Ok(())
    }
    fn regular(path: &Path, bytes: u64) -> InputResult<File> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
            .map_err(|_| InputBindingError::Read)?;
        let m = file.metadata().map_err(|_| InputBindingError::Read)?;
        if !m.is_file() || m.len() != bytes {
            return Err(InputBindingError::Metadata);
        }
        Ok(file)
    }
    pub(super) fn freeze_file(
        source: &Path,
        _owner_root: &Path,
        pin: (&str, u64, &str),
    ) -> InputResult<File> {
        let directory = std::fs::symlink_metadata(source).map_err(|_| InputBindingError::Read)?;
        if !directory.is_dir() || directory.file_type().is_symlink() {
            return Err(InputBindingError::Metadata);
        }
        let file = regular(&source.join(pin.0), pin.1)?;
        verify(&file, pin.1, pin.2)?;
        Ok(file)
    }
    fn verify(file: &File, bytes: u64, pin: &str) -> InputResult<()> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(SCRATCH)
            .map_err(|_| InputBindingError::Allocation)?;
        buffer.resize(SCRATCH, 0);
        let mut hasher = Sha256::new();
        let mut offset = 0u64;
        while offset != bytes {
            let n = (bytes - offset).min(SCRATCH as u64) as usize;
            read_exact_at(file, &mut buffer[..n], offset).map_err(|_| InputBindingError::Read)?;
            hasher.update(&buffer[..n]);
            offset += n as u64;
        }
        let actual: [u8; 32] = hasher.finalize().into();
        let mut expected = [0u8; 32];
        if pin.len() != 64 {
            return Err(InputBindingError::Metadata);
        }
        for (i, byte) in expected.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16)
                .map_err(|_| InputBindingError::Metadata)?;
        }
        if actual != expected {
            return Err(InputBindingError::Metadata);
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn a_file_of_the_wrong_length_or_digest_is_refused_and_writers_are_kept_out() {
            let dir = std::env::temp_dir().join(format!("leleka-mtp-win-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("w.bin"), b"abc").unwrap();
            // sha256("abc")
            let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
            let file = freeze_file(&dir, &dir, ("w.bin", 3, good)).unwrap();
            assert!(std::fs::OpenOptions::new().write(true).open(dir.join("w.bin")).is_err());
            drop(file);
            assert!(matches!(freeze_file(&dir, &dir, ("w.bin", 4, good)), Err(InputBindingError::Metadata)));
            assert!(matches!(
                freeze_file(&dir, &dir, ("w.bin", 3, &good.replace("ba78", "ba79"))),
                Err(InputBindingError::Metadata)
            ));
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}

#[cfg(any(target_os = "linux", all(test, target_os = "macos")))]
mod backing {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    use std::{
        fs::{self, DirBuilder, OpenOptions, Permissions},
        io::Write,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };
    const SCRATCH: usize = 8 * 1024 * 1024;
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 0x20000 | 0x800; // O_NOFOLLOW | O_NONBLOCK
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x100 | 0x4;
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    type Inode = (u64, u64);
    fn inode(m: &fs::Metadata) -> Inode {
        (m.dev(), m.ino())
    }
    fn regular(path: &Path, bytes: u64) -> InputResult<File> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(FLAGS)
            .open(path)
            .map_err(|_| InputBindingError::Read)?;
        let m = file.metadata().map_err(|_| InputBindingError::Read)?;
        if !m.is_file() || m.len() != bytes {
            return Err(InputBindingError::Metadata);
        }
        Ok(file)
    }
    fn root(path: &Path) -> InputResult<(PathBuf, u32)> {
        let m = fs::symlink_metadata(path).map_err(|_| InputBindingError::Read)?;
        if !m.is_dir() || m.file_type().is_symlink() || m.mode() & 0o7777 != 0o700 {
            return Err(InputBindingError::Metadata);
        }
        let canonical = path.canonicalize().map_err(|_| InputBindingError::Read)?;
        if inode(&m) != inode(&fs::metadata(&canonical).map_err(|_| InputBindingError::Read)?) {
            return Err(InputBindingError::Metadata);
        }
        Ok((canonical, m.uid()))
    }
    struct OwnedCopy {
        directory: PathBuf,
        path: PathBuf,
        directory_inode: Inode,
        file_inode: Option<Inode>,
    }
    impl OwnedCopy {
        fn create(root: &Path, uid: u32) -> InputResult<Self> {
            for _ in 0..128 {
                let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
                let directory = root.join(format!(".leleka-mtp-{}-{serial}", std::process::id()));
                match DirBuilder::new().mode(0o700).create(&directory) {
                    Ok(()) => {
                        let m = fs::symlink_metadata(&directory)
                            .map_err(|_| InputBindingError::Read)?;
                        let own = Self {
                            path: directory.join("weights"),
                            directory,
                            directory_inode: inode(&m),
                            file_inode: None,
                        };
                        if !m.is_dir() || m.uid() != uid || m.mode() & 0o7777 != 0o700 {
                            return Err(InputBindingError::Metadata);
                        }
                        return Ok(own);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(_) => return Err(InputBindingError::Read),
                }
            }
            Err(InputBindingError::Busy)
        }
        fn writer(&mut self, uid: u32) -> InputResult<File> {
            let f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(FLAGS)
                .open(&self.path)
                .map_err(|_| InputBindingError::Read)?;
            let m = f.metadata().map_err(|_| InputBindingError::Read)?;
            self.file_inode = Some(inode(&m));
            if !m.is_file() || m.uid() != uid || m.nlink() != 1 || m.mode() & 0o7777 != 0o600 {
                return Err(InputBindingError::Metadata);
            }
            Ok(f)
        }
        fn owns_directory(&self) -> bool {
            fs::symlink_metadata(&self.directory)
                .is_ok_and(|m| m.is_dir() && inode(&m) == self.directory_inode)
        }
        fn owns_file(&self) -> bool {
            fs::symlink_metadata(&self.path)
                .is_ok_and(|m| m.is_file() && Some(inode(&m)) == self.file_inode)
        }
        fn detach(&mut self) -> InputResult<()> {
            if !self.owns_directory() || !self.owns_file() {
                return Err(InputBindingError::Metadata);
            }
            fs::remove_file(&self.path).map_err(|_| InputBindingError::Read)?;
            self.file_inode = None;
            fs::remove_dir(&self.directory).map_err(|_| InputBindingError::Read)
        }
    }
    impl Drop for OwnedCopy {
        fn drop(&mut self) {
            if self.owns_directory() {
                if self.owns_file() {
                    let _ = fs::remove_file(&self.path);
                }
                let _ = fs::remove_dir(&self.directory);
            }
        }
    }
    fn copy_exact<R: Read, W: Write>(
        source: &mut R,
        destination: &mut W,
        bytes: u64,
    ) -> InputResult<()> {
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(SCRATCH)
            .map_err(|_| InputBindingError::Allocation)?;
        buffer.resize(SCRATCH, 0);
        let mut remaining = bytes;
        while remaining != 0 {
            let n = remaining.min(SCRATCH as u64) as usize;
            source
                .read_exact(&mut buffer[..n])
                .map_err(|_| InputBindingError::Read)?;
            destination
                .write_all(&buffer[..n])
                .map_err(|_| InputBindingError::Read)?;
            remaining -= n as u64;
        }
        if source
            .read(&mut buffer[..1])
            .map_err(|_| InputBindingError::Read)?
            != 0
        {
            return Err(InputBindingError::Range);
        }
        Ok(())
    }
    fn freeze(source: &mut File, owner_root: &Path, bytes: u64) -> InputResult<File> {
        let (root, uid) = root(owner_root)?;
        let mut own = OwnedCopy::create(&root, uid)?;
        let mut writer = own.writer(uid)?;
        copy_exact(source, &mut writer, bytes)?;
        writer.sync_all().map_err(|_| InputBindingError::Read)?;
        writer
            .set_permissions(Permissions::from_mode(0o400))
            .map_err(|_| InputBindingError::Read)?;
        let reader = regular(&own.path, bytes)?;
        let m = reader.metadata().map_err(|_| InputBindingError::Read)?;
        if Some(inode(&m)) != own.file_inode || m.mode() & 0o7777 != 0o400 || m.nlink() != 1 {
            return Err(InputBindingError::Metadata);
        }
        drop(writer);
        own.detach()?;
        if reader
            .metadata()
            .map_err(|_| InputBindingError::Read)?
            .nlink()
            != 0
        {
            return Err(InputBindingError::Metadata);
        }
        Ok(reader)
    }
    pub(super) fn freeze_file(
        source: &Path,
        owner_root: &Path,
        pin: (&str, u64, &str),
    ) -> InputResult<File> {
        let directory = fs::symlink_metadata(source).map_err(|_| InputBindingError::Read)?;
        if !directory.is_dir() || directory.file_type().is_symlink() {
            return Err(InputBindingError::Metadata);
        }
        let mut original = regular(&source.join(pin.0), pin.1)?;
        let mut frozen = freeze(&mut original, owner_root, pin.1)?;
        verify(&mut frozen, pin.1, pin.2)?;
        Ok(frozen)
    }
    fn verify(file: &mut File, bytes: u64, pin: &str) -> InputResult<()> {
        use std::io::{Seek, SeekFrom};
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(SCRATCH)
            .map_err(|_| InputBindingError::Allocation)?;
        buffer.resize(SCRATCH, 0);
        file.seek(SeekFrom::Start(0))
            .map_err(|_| InputBindingError::Read)?;
        let mut hasher = Sha256::new();
        let mut remaining = bytes;
        while remaining != 0 {
            let n = remaining.min(SCRATCH as u64) as usize;
            file.read_exact(&mut buffer[..n])
                .map_err(|_| InputBindingError::Read)?;
            hasher.update(&buffer[..n]);
            remaining -= n as u64;
        }
        if file
            .read(&mut buffer[..1])
            .map_err(|_| InputBindingError::Read)?
            != 0
        {
            return Err(InputBindingError::Range);
        }
        let actual: [u8; 32] = hasher.finalize().into();
        let mut expected = [0u8; 32];
        if pin.len() != 64 {
            return Err(InputBindingError::Metadata);
        }
        for (i, byte) in expected.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&pin[i * 2..i * 2 + 2], 16)
                .map_err(|_| InputBindingError::Metadata)?;
        }
        if actual != expected {
            return Err(InputBindingError::Metadata);
        }
        file.seek(SeekFrom::Start(0))
            .map_err(|_| InputBindingError::Read)?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::{Cursor, Seek, SeekFrom};
        struct Fixture(PathBuf);
        impl Fixture {
            fn new() -> Self {
                let parent =
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/stra169-mtp-binder");
                fs::create_dir_all(&parent).unwrap();
                loop {
                    let root = parent.join(format!(
                        "tiny-{}-{}",
                        std::process::id(),
                        SERIAL.fetch_add(1, Ordering::Relaxed)
                    ));
                    match DirBuilder::new().mode(0o700).create(&root) {
                        Ok(()) => return Self(root),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                        Err(e) => panic!("fixture: {e}"),
                    }
                }
            }
            fn source(&self) -> File {
                fs::write(self.0.join("source"), b"abc").unwrap();
                regular(&self.0.join("source"), 3).unwrap()
            }
        }
        impl Drop for Fixture {
            fn drop(&mut self) {
                fs::remove_dir_all(&self.0).unwrap();
            }
        }
        #[test]
        fn frozen_same_fd_hash_owner_and_source_independence() {
            let f = Fixture::new();
            let mut source = f.source();
            let original = inode(&source.metadata().unwrap());
            let mut frozen = freeze(&mut source, &f.0, 3).unwrap();
            assert_ne!(inode(&frozen.metadata().unwrap()), original);
            assert_eq!(frozen.metadata().unwrap().nlink(), 0);
            assert_eq!(frozen.metadata().unwrap().mode() & 0o7777, 0o400);
            assert!((&frozen).write_all(b"replace").is_err());
            fs::write(f.0.join("source"), b"new").unwrap();
            assert_eq!(read_exact_range(&frozen, 0, 3).unwrap(), b"abc");
            verify(
                &mut frozen,
                3,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )
            .unwrap();
            assert_eq!(
                verify(&mut frozen, 3, &"0".repeat(64)),
                Err(InputBindingError::Metadata)
            );
            assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
        }
        #[test]
        fn copy_short_extra_write_failures_leave_no_owners() {
            let f = Fixture::new();
            for bytes in [2, 4] {
                let mut source = f.source();
                assert!(freeze(&mut source, &f.0, bytes).is_err());
                assert_eq!(fs::read_dir(&f.0).unwrap().count(), 1);
            }
            assert!(copy_exact(&mut Cursor::new(b"abc"), &mut &mut [0u8; 1][..], 3).is_err());
        }
        #[test]
        fn symlink_length_root_permission_and_hash_fail_closed() {
            use std::os::unix::fs::symlink;
            let f = Fixture::new();
            drop(f.source());
            symlink(f.0.join("source"), f.0.join("link")).unwrap();
            assert!(regular(&f.0.join("link"), 3).is_err());
            assert!(regular(&f.0, 3).is_err());
            assert!(regular(&f.0.join("source"), 4).is_err());
            symlink(&f.0, f.0.join("root-link")).unwrap();
            assert!(root(&f.0.join("root-link")).is_err());
            assert!(freeze_file(&f.0, &f.0, ("source", 3, &"0".repeat(64))).is_err());
            assert_eq!(fs::read_dir(&f.0).unwrap().count(), 3);
            fs::set_permissions(&f.0, Permissions::from_mode(0o755)).unwrap();
            assert!(root(&f.0).is_err());
        }
        #[test]
        fn failed_cleanup_or_replaced_inode_never_deletes_unowned_file() {
            let f = Fixture::new();
            let uid = fs::metadata(&f.0).unwrap().uid();
            let mut own = OwnedCopy::create(&f.0, uid).unwrap();
            drop(own.writer(uid).unwrap());
            let sentinel = own.directory.join("sentinel");
            fs::write(&sentinel, b"keep").unwrap();
            assert_eq!(own.detach(), Err(InputBindingError::Read));
            drop(own);
            assert_eq!(fs::read(&sentinel).unwrap(), b"keep");
            let mut own = OwnedCopy::create(&f.0, uid).unwrap();
            let mut writer = own.writer(uid).unwrap();
            writer.write_all(b"old").unwrap();
            writer.seek(SeekFrom::Start(0)).unwrap();
            let replaced = own.path.clone();
            fs::remove_file(&replaced).unwrap();
            fs::write(&replaced, b"keep").unwrap();
            assert_eq!(own.detach(), Err(InputBindingError::Metadata));
            drop(writer);
            drop(own);
            assert_eq!(fs::read(replaced).unwrap(), b"keep");
        }
        #[test]
        fn real_plane_reader_selects_expert_gate_up_down_and_last_rows() {
            // An unverified synthetic plane file tests layout only; it never
            // becomes MtpWeights or a serving capability.
            let f = Fixture::new();
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(f.0.join("planes"))
                .unwrap();
            file.set_len(2 * EXPERT_BLOB).unwrap();
            use std::os::unix::fs::FileExt;
            let cases = [
                (MtpExpertMatrix::Gate, 0, 0u64, 1_228_800u64, 40, 11u8),
                (MtpExpertMatrix::Up, 0, 640, 1_228_880, 40, 22),
                (MtpExpertMatrix::Gate, 639, 817_920, 1_331_040, 40, 33),
                (MtpExpertMatrix::Up, 639, 818_560, 1_331_120, 40, 44),
                (MtpExpertMatrix::Down, 2559, 1_228_640, 1_382_380, 10, 55),
            ];
            for expert in 0..2u32 {
                let base = u64::from(expert) * EXPERT_BLOB;
                for &(_, _, code, scale, blocks, value) in &cases {
                    file.write_all_at(&vec![value + expert as u8; blocks * 16], base + code)
                        .unwrap();
                    file.write_all_at(&[0, 0x3c].repeat(blocks), base + scale)
                        .unwrap();
                }
            }
            for expert in 0..2 {
                for &(matrix, row, _, _, blocks, value) in &cases {
                    let result = read_expert_rows(&file, expert, matrix, row, 1).unwrap();
                    let mut one = vec![0, 0x3c];
                    one.extend(vec![value + expert as u8; 16]);
                    assert_eq!(result.bytes(), one.repeat(blocks));
                    assert_eq!(result.kind(), MtpKind::Q2_0);
                    assert_eq!(result.rows(), 1);
                }
            }
            assert!(read_expert_rows(&file, 512, MtpExpertMatrix::Gate, 0, 1).is_err());
            assert!(read_expert_rows(&file, 0, MtpExpertMatrix::Gate, 640, 1).is_err());
            assert!(read_expert_rows(&file, 0, MtpExpertMatrix::Down, 2560, 1).is_err());
        }
    }
}

#[cfg(test)]
#[path = "qwen4exp_mtp/tests.rs"]
mod tests;

#[path = "qwen4exp_mtp/pack_identity_fn.rs"]
mod pack_identity_fn;
#[allow(unused_imports)]
pub(super) use pack_identity_fn::pack_identity;
#[allow(unused_imports)]
use pack_identity_fn::descriptor;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::pinned_dense_bytes;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_roles;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_name;
#[allow(unused_imports)]
pub(crate) use pack_identity_fn::rt_dense_shape;
#[path = "qwen4exp_mtp/impl_mtpweights.rs"]
mod impl_mtpweights;
#[allow(unused_imports)]
use impl_mtpweights::validate_identity;
#[path = "qwen4exp_mtp/read_expert_rows_fn.rs"]
mod read_expert_rows_fn;
#[allow(unused_imports)]
use read_expert_rows_fn::read_expert_rows;
#[allow(unused_imports)]
use read_expert_rows_fn::row_range;
#[allow(unused_imports)]
use read_expert_rows_fn::allocate;
#[allow(unused_imports)]
use read_expert_rows_fn::read_exact_range;
#[allow(unused_imports)]
use read_expert_rows_fn::interleave_q2;
#[allow(unused_imports)]
use read_expert_rows_fn::validate_numeric;
