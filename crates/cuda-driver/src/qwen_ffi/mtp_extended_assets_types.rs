//! Receipt-pinned assets of the extended MTP kernels and of the full S2 expert kernels.
//! Also the launch-argument records: Storage is the raw parameter block and Arguments is its owning handle.

use super::{Asset, Layout, MTP_GR_RECEIPT, MTP_S2_RECEIPT, NonNull, Operation, Receipt, c_void};

pub(super) const MTP_EXTENDED_ASSETS: [Asset; 9] = [
    Asset {
        operation: Operation::MtpGrAttentionDown,
        ptx: concat!(include_str!("../mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrAttentionUp,
        ptx: concat!(include_str!("../mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrMlpDown,
        ptx: concat!(include_str!("../mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpGrMlpUp,
        ptx: concat!(include_str!("../mtp_gr_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_GR_RECEIPT,
        pin: MTP_GR_RECEIPT,
    },
    Asset {
        operation: Operation::MtpQuant2560,
        ptx: concat!(include_str!("../mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpQuant640,
        ptx: concat!(include_str!("../mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2GateUp,
        ptx: concat!(include_str!("../mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2Down,
        ptx: concat!(include_str!("../mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2Swiglu,
        ptx: concat!(include_str!("../mtp_s2_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_RECEIPT,
        pin: MTP_S2_RECEIPT,
    },
];
// Exact new full-bank geometry proof; existing tile assets retain their module.
pub(super) const MTP_S2_FULL_RECEIPT: Receipt = Receipt {
    source_sha256: [
        0x63, 0x49, 0xa3, 0xc3, 0xe1, 0xb4, 0x6e, 0x1e, 0x89, 0x19, 0xaf, 0xfe, 0xb5, 0x60, 0xa7, 0x0e, 0x23, 0x2a,
        0x47, 0xe1, 0x51, 0xc9, 0x0c, 0xc1, 0x77, 0xde, 0xd2, 0x88, 0x84, 0xfb, 0xfe, 0x12,
    ],
    ptx_sha256: [
        0x43, 0x81, 0x4a, 0x9c, 0x17, 0x9a, 0xba, 0xba, 0x8f, 0xe0, 0xa8, 0x0b, 0x88, 0xa3, 0x15, 0xbc, 0x94, 0xc4,
        0x38, 0xf3, 0x9b, 0x38, 0x42, 0xf4, 0xe4, 0x30, 0x1e, 0x96, 0xa0, 0x32, 0xf7, 0x8d,
    ],
    qualification_receipt: "STRA-172 f05040fb-af66-4112-84bd-34d4cdcf9eae; independent frozen47d85033; actual \
        log355b310041afd479dd82f96b73fc782e4fd0757e77106c68b544d6d86e98536a",
    comparison: "NEW full-vs40legacy-vsoriginal:115200 exact paired words,18finite/6late/4badIDs; oracle \
        cubin38c0ca6fd0cdd9d9af39f657f407cfbd9df3919747c4e7cf260ed88079061621; \
        helperdfa0f329d9fd40657fd14651866fa92b72d43feb1d4e71e0c877f29eebd10a17; \
        ELFa50c4361380a1ae7f0fda14cf590068ecd565fb15ca0bd6c7b9239c61b0e51eb; \
        corpus723d44b9a561198b59db508926d7897cfb807c308d7de33e3f9469eab7613dea; component-only,no \
        fullmodel/performance claim",
    ..MTP_S2_RECEIPT
};
pub(super) const MTP_S2_FULL_ASSETS: [Asset; 2] = [
    Asset {
        operation: Operation::MtpS2GateUpFull,
        ptx: concat!(include_str!("../mtp_s2_full_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_FULL_RECEIPT,
        pin: MTP_S2_FULL_RECEIPT,
    },
    Asset {
        operation: Operation::MtpS2DownFull,
        ptx: concat!(include_str!("../mtp_s2_full_fixed.ptx"), "\0").as_bytes(),
        receipt: MTP_S2_FULL_RECEIPT,
        pin: MTP_S2_FULL_RECEIPT,
    },
];

pub(super) struct Storage {
    pub(super) addresses: [u64; 9],
    pub(super) rows: u32,
    pub(super) columns: u32,
    pub(super) epsilon: f32,
    pub(super) integer: u32,
    pub(super) parameters: [*mut c_void; 10],
}
pub(in super::super) struct Arguments {
    pub(super) storage: NonNull<Storage>,
    pub(super) layout: Layout,
    pub(super) operation: Operation,
    #[cfg(test)]
    pub(super) drop_observer: Option<std::rc::Rc<std::cell::Cell<usize>>>,
}
